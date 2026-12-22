"""
字段召回节点

负责根据关键词从字段向量知识库中召回候选字段
它解决的是“用户问题可能对应哪些数据库字段”的问题
本章的主线是：关键词扩展 -> Embedding -> Qdrant 相似度检索 -> ColumnInfo 去重
"""

import time

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime
from qdrant_client.http import models

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_recall, log_stage
from app.agent.llm import llm_diverse
from app.agent.recall_batch import embed_keywords
from app.agent.recall_fallback import degraded_result
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.deadline import deadline_from
from app.core.log import logger
from app.entities.column_info import ColumnInfo
from app.prompt.prompt_loader import load_prompt


async def recall_column(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的字段元数据"""

    writer = runtime.stream_writer
    step = "召回字段信息"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("recall")
        # state 保存图内业务中间结果：原始问题和上游抽取出的关键词
        keywords = state["keywords"]
        query = state["query"]
        # context 保存外部运行时工具：向量仓储和 Embedding 客户端
        column_qdrant_repository = runtime.context["column_qdrant_repository"]
        embedding_client = runtime.context["embedding_client"]

        # 用 LLM 把用户问法扩展成“字段语义”列表，例如“销售总额”可扩展出“销售金额”
        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_column_recall"),
            input_variables=["query"],
        )
        # 提示词要求模型只输出 JSON 数组，解析后 result 就是 list[str]
        output_parser = JsonOutputParser()
        # LCEL 管道：填充提示词 -> 调用模型 -> 解析 JSON
        # 关键词扩展需要多样性，用 high-temperature 的实例；
        # SQL 生成和过滤仍然用 T=0 的 llm
        chain = prompt | llm_diverse | output_parser

        # 剩余时间不够一次扩展开销时就不发起；外层总预算也会兜底
        if deadline.expired():
            logger.warning("召回阶段预算耗尽，跳过字段关键词扩展")
            result = []
        else:
            result = await chain.ainvoke({"query": query})

        # 原始关键词和 LLM 扩展词一起参与召回；set 去重，避免重复请求同一关键词
        all_keywords = set(keywords + result)

        # 检索参数从配置读，不写死在仓储默认值里。
        # 节点是「选多少」的决策方：它知道这次召回是字段、指标还是取值，
        # 三者的分数含义和库规模都不同。
        # context 里带 recall_config 时优先用它 —— 第 46 项扫阈值走这条路。
        recall_config = runtime.context.get("recall_config") or app_config.recall
        column_recall_config = recall_config.column

        # 第 21 项：表级前置路由召回的候选表决定字段检索范围。
        # 没有候选表（路由降级或旧调用方未提供）时退回全库检索，
        # 保证单个新节点的失败不会把字段召回变成空结果。
        candidate_table_ids = [
            table_info.id
            for table_info, _score in (state.get("retrieved_table_infos") or [])
        ]
        table_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="table_id",
                        match=models.MatchAny(any=candidate_table_ids),
                    )
                ]
            )
            if candidate_table_ids
            else None
        )
        if table_filter is None:
            logger.warning("表级路由无候选表，字段召回退回全库检索")

        # 查询词先批量转成向量，再一次性提交 Qdrant 批量检索
        keyword_embeddings = await embed_keywords(
            embedding_client, list(all_keywords), deadline
        )
        embeddings = [embedding for _keyword, embedding in keyword_embeddings]
        if embeddings and deadline.remaining() <= 0.2:
            logger.warning("召回阶段预算不足，提前结束字段召回")
            embeddings = []
        current_column_infos_batches: list[list[tuple[ColumnInfo, float]]] = []
        if embeddings:
            current_column_infos_batches = await column_qdrant_repository.search_batch(
                embeddings,
                score_threshold=column_recall_config.score_threshold,
                limit=column_recall_config.limit,
                query_filter=table_filter,
            )

        # 用字段 id 做唯一键，因为多个关键词、同一字段的多个向量点都可能命中同一个字段
        # 同一字段被多次命中时保留分数最高的一次
        column_info_map: dict[str, tuple[ColumnInfo, float]] = {}
        for current_column_infos in current_column_infos_batches:
            for column_info, score in current_column_infos:
                existing = column_info_map.get(column_info.id)
                if existing is None or score > existing[1]:
                    column_info_map[column_info.id] = (column_info, score)

        # 写回 state 的是去重后的 (ColumnInfo, 分数) 列表，按分数降序；
        # 不暴露 Qdrant 原始 point 结构
        retrieved_column_infos: list[tuple[ColumnInfo, float]] = sorted(
            column_info_map.values(), key=lambda item: item[1], reverse=True
        )

        # 这是字段召回率的分母来源。记在写回 State 之前：
        # 后面的 merge 会补主外键、filter 会裁剪，那些都不属于「召回」这一步。
        column_scores = {
            column_info.id: score for column_info, score in retrieved_column_infos
        }
        log_recall("column", column_scores.keys(), column_scores)

        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_column_infos": retrieved_column_infos}
    except Exception as e:
        # 召回失败不中断链路：其它两路的结果仍然有价值。
        # 但降级必须可见，否则用户会在不知情的情况下拿到残缺上下文生成的结果。
        writer({"type": "progress", "step": step, "status": "error"})
        return degraded_result(step, e, "retrieved_column_infos")
    finally:
        log_stage("recall_column", time.perf_counter() - started)
