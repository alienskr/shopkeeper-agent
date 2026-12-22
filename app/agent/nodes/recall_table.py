"""
表级前置路由节点

负责先根据用户问题召回少量候选表。原来的链路是「字段召回反推出表」，
在 3000 张表规模下，全局字段检索会被无关表的语义近邻占满 top-k，
再按 table_id 分组得到的候选表既多又杂。

改用表级向量库（表名 + 描述 + 业务域）先选表，后续 recall_column
按候选表的 table_id 过滤字段检索范围。表级检索直接用抽取的关键词，
不额外调 LLM 扩展，避免在字段召回前再增加一次 LLM 往返。
表元数据的 priority 会按配置权重加到相似度上，热点表优先召回。
"""

import time

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_recall, log_stage
from app.agent.recall_batch import embed_keywords
from app.agent.recall_fallback import degraded_result
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.deadline import deadline_from
from app.core.log import logger
from app.entities.table_info import TableInfo


async def recall_table(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的候选表"""

    writer = runtime.stream_writer
    step = "召回候选表"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("recall")
        keywords = state["keywords"]
        table_qdrant_repository = runtime.context["table_qdrant_repository"]
        embedding_client = runtime.context["embedding_client"]

        recall_config = runtime.context.get("recall_config") or app_config.recall
        table_recall_config = recall_config.table

        # 关键词批量向量化，再一次性提交表级向量库批量检索
        keyword_embeddings = await embed_keywords(
            embedding_client, list(keywords), deadline
        )
        embeddings = [embedding for _keyword, embedding in keyword_embeddings]
        if embeddings and deadline.remaining() <= 0.2:
            logger.warning("召回阶段预算不足，提前结束表级路由")
            embeddings = []
        current_table_infos_batches: list[list[tuple[TableInfo, float]]] = []
        if embeddings:
            current_table_infos_batches = await table_qdrant_repository.search_batch(
                embeddings,
                # 余弦相似度下界，先取回候选再在节点里做加权阈值判断
                score_threshold=-1.0,
                limit=table_recall_config.limit,
            )

        # 同一张表可能被多个关键词命中（且有多个向量点），保留分数最高的一次。
        # Qdrant 侧不再按原始阈值提前裁剪，交给节点用优先级加权后的有效分数判断，
        # 这样热点表可以在略低于阈值时被拉回候选。
        table_info_map: dict[str, tuple[TableInfo, float]] = {}
        for current_table_infos in current_table_infos_batches:
            for table_info, raw_score in current_table_infos:
                effective_score = (
                    raw_score
                    + table_recall_config.priority_weight * table_info.priority
                )
                if effective_score < table_recall_config.score_threshold:
                    continue
                existing = table_info_map.get(table_info.id)
                if existing is None or effective_score > existing[1]:
                    table_info_map[table_info.id] = (table_info, effective_score)

        # 有效分数高的表排前面，后续按范围过滤或裁剪时顺序有依据
        retrieved_table_infos: list[tuple[TableInfo, float]] = sorted(
            table_info_map.values(), key=lambda item: item[1], reverse=True
        )
        table_scores = {
            table_info.id: score for table_info, score in retrieved_table_infos
        }
        log_recall("table", table_scores.keys(), table_scores)
        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_table_infos": retrieved_table_infos}
    except Exception as e:
        # 表级路由失败不中断链路：字段召回会退回全库检索，但降级必须可见
        writer({"type": "progress", "step": step, "status": "error"})
        return degraded_result(step, e, "retrieved_table_infos")
    finally:
        log_stage("recall_table", time.perf_counter() - started)
