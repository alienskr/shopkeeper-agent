"""
候选字段重排节点

第 22 项：在 filter_table 之前用 cross-encoder 给候选字段打分，把语义候选
压缩到 top_n。召回阶段可以宽松，进入过滤提示词的候选必须窄，否则 YAML
提示词过长、过滤模型选择准确率下降。

只重排「可裁候选」：有向量召回分数或命中了字段取值的字段。
结构必需字段不参与裁剪，直接保留：
- 主外键：join 依赖
- 指标 relevant_columns：第 42 项的口径硬保证
- measure 和 dim_date 时间列：第 26 项确定性补齐

节点只写 table_infos，不改 candidate_table_infos。后者是对账节点的完整
候选池，用来找回被 filter_table 剔掉的指标依赖字段。
"""

import copy
import time

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_rerank, log_stage
from app.agent.implicit_columns import IMPLICIT_ROLES, TIME_TABLE_NAMES
from app.agent.state import ColumnInfoState, DataAgentState, TableInfoState
from app.clients.reranker_client_manager import reranker_client_manager
from app.conf.app_config import app_config
from app.core.deadline import deadline_from
from app.core.log import logger

# 主外键是 join 的必需字段，reranker 不能裁掉
JOIN_ROLES = ("primary_key", "foreign_key")
# cross-encoder 输入文本长度上限，避免长描述挤占模型的 512 token 窗口
MAX_TEXT_LENGTH = 300


def _build_text(column: ColumnInfoState) -> str:
    """把字段拼成一段短文本送给 cross-encoder"""
    parts = [
        column.get("name") or "",
        column.get("description") or "",
        "、".join(column.get("alias") or []),
    ]
    values = column.get("retrieved_values") or []
    if values:
        parts.append("取值：" + "、".join(str(value) for value in values[:5]))
    text = " | ".join(part for part in parts if part)
    return text[:MAX_TEXT_LENGTH]


def _collect_state(
    table_infos: list[TableInfoState],
    state: DataAgentState,
) -> tuple[set[str], set[str]]:
    """返回 (protected_ids, vector_score_ids)

    - protected_ids：无条件保留、不送 reranker 的字段
    - vector_score_ids：第一轮 Qdrant 召回调过分的字段
    """
    vector_score_ids = {
        column_info.id
        for column_info, _score in (state.get("retrieved_column_infos") or [])
    }

    protected_ids: set[str] = {
        column_id
        for metric_info in (state.get("metric_infos") or [])
        for column_id in (metric_info.get("relevant_columns") or [])
    }
    protected_roles = set(JOIN_ROLES) | set(IMPLICIT_ROLES)
    for table_info in table_infos:
        for column_info in table_info["columns"]:
            if (
                column_info.get("role") in protected_roles
                or table_info.get("name") in TIME_TABLE_NAMES
            ):
                protected_ids.add(column_info["id"])

    return protected_ids, vector_score_ids


def _is_rerankable(
    column_info: ColumnInfoState,
    protected_ids: set[str],
    vector_score_ids: set[str],
) -> bool:
    """有向量分数或取值命中的语义字段才参与裁剪"""
    if column_info["id"] in protected_ids:
        return False
    return column_info["id"] in vector_score_ids or bool(
        column_info.get("retrieved_values")
    )


def _priority(
    column_info: ColumnInfoState,
    vector_scores: dict[str, float],
) -> tuple[int, float]:
    """候选超过 input_limit 时的截取顺序

    取值命中是用户问题里直接出现的值，优先级高于纯向量候选；
    其余按向量召回分数降序。没有分数的取值命中字段用 -inf 兜底排在
    同组内靠后的位置，但仍在普通向量候选之前。
    """
    has_values = 0 if column_info.get("retrieved_values") else 1
    return has_values, -vector_scores.get(column_info["id"], float("-inf"))


def _select_ids(
    sent_candidates: list[ColumnInfoState],
    scores: list[tuple[int, float]],
    top_n: int,
) -> list[str]:
    """根据 reranker 分数得到按相关性降序的字段 id

    - 只接受 sent_candidates 范围内的下标
    - 去重后取前 top_n
    - 返回分数不足时，把没返回的候选按输入顺序补在后面（保证候选不因
      服务只返回部分结果而消失）
    """
    selected: list[str] = []
    seen: set[str] = set()
    for index, _score in scores:
        if not 0 <= index < len(sent_candidates):
            continue
        column_id = sent_candidates[index]["id"]
        if column_id in seen:
            continue
        seen.add(column_id)
        selected.append(column_id)
        if len(selected) >= top_n:
            return selected

    for column_info in sent_candidates:
        if len(selected) >= top_n:
            break
        if column_info["id"] not in seen:
            seen.add(column_info["id"])
            selected.append(column_info["id"])
    return selected


async def rerank_columns(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """用 cross-encoder 重排并裁剪候选字段"""

    writer = runtime.stream_writer
    step = "重排候选字段"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)
    table_infos: list[TableInfoState] = state["table_infos"]

    recall_config = runtime.context.get("recall_config") or app_config.recall
    rerank_config = recall_config.rerank

    protected_ids, vector_score_ids = _collect_state(table_infos, state)
    candidates = [
        column_info
        for table_info in table_infos
        for column_info in table_info["columns"]
        if _is_rerankable(column_info, protected_ids, vector_score_ids)
    ]
    before = len(candidates)

    try:
        deadline.begin_stage("rerank")

        if not candidates or before <= rerank_config.top_n:
            log_rerank(
                before,
                before,
                skipped="small_pool",
                elapsed=time.perf_counter() - started,
            )
            writer({"type": "progress", "step": step, "status": "success"})
            return {"table_infos": table_infos}

        if deadline.remaining() <= 0.5:
            log_rerank(
                before, before, skipped="budget", elapsed=time.perf_counter() - started
            )
            writer({"type": "progress", "step": step, "status": "success"})
            return {"table_infos": table_infos}

        vector_scores = {
            column_info.id: score
            for column_info, score in (state.get("retrieved_column_infos") or [])
        }
        if len(candidates) > rerank_config.input_limit:
            sent_candidates = sorted(
                candidates,
                key=lambda column_info: _priority(column_info, vector_scores),
            )[: rerank_config.input_limit]
        else:
            sent_candidates = candidates

        texts = [_build_text(column_info) for column_info in sent_candidates]
        scores = await reranker_client_manager.client.rerank(state["query"], texts)
        if not scores:
            raise ValueError("reranker 没有返回任何有效分数")
        selected_ids = _select_ids(sent_candidates, scores, rerank_config.top_n)

        # 结构必需字段不在 selected_ids 里时追加到末尾；构造带排序键的完整
        # 保留集合，交给重建函数统一裁剪和排序
        final_rank: dict[str, int] = {
            column_id: rank for rank, column_id in enumerate(selected_ids)
        }
        next_rank = len(final_rank)
        for table_info in table_infos:
            for column_info in table_info["columns"]:
                if (
                    column_info["id"] in protected_ids
                    and column_info["id"] not in final_rank
                ):
                    final_rank[column_info["id"]] = next_rank
                    next_rank += 1

        rebuilt = _rebuild_from_rank(table_infos, final_rank)
        log_rerank(before, len(selected_ids), elapsed=time.perf_counter() - started)
        writer({"type": "progress", "step": step, "status": "success"})
        return {"table_infos": rebuilt}

    except Exception as e:
        # rerank 是质量增强，不中断问数：失败时保留完整候选和向量分数顺序
        logger.warning(f"{step}失败，沿用召回分数顺序：{type(e).__name__}: {e}")
        log_rerank(
            before, before, skipped="error", elapsed=time.perf_counter() - started
        )
        writer({"type": "progress", "step": step, "status": "success"})
        return {"table_infos": table_infos}
    finally:
        log_stage("rerank_columns", time.perf_counter() - started)


def _rebuild_from_rank(
    table_infos: list[TableInfoState],
    rank_by_id: dict[str, int],
) -> list[TableInfoState]:
    """按 id->排名 保留字段并重建表上下文

    字段和表都按排名升序；排名相同的（同一表多个字段）用原始下标保证稳定。
    没有保留字段的表去掉。
    """
    rebuilt: list[TableInfoState] = []
    table_rank: list[tuple[int, TableInfoState]] = []
    for table_info in table_infos:
        kept: list[tuple[tuple[int, int], ColumnInfoState]] = []
        for original_index, column_info in enumerate(table_info["columns"]):
            rank = rank_by_id.get(column_info["id"])
            if rank is not None:
                kept.append(((rank, original_index), column_info))
        if not kept:
            continue
        kept.sort(key=lambda item: item[0])
        new_table = copy.deepcopy(table_info)
        new_table["columns"] = [column_info for _, column_info in kept]
        table_rank.append((min(key[0] for key, _ in kept), new_table))

    table_rank.sort(key=lambda item: item[0])
    rebuilt = [table_info for _, table_info in table_rank]
    return rebuilt
