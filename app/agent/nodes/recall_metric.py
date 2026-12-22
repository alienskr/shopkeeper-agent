"""
指标召回节点

负责根据用户问题从指标向量知识库中召回候选指标
它帮助 Agent 把“销售额 转化率 客单价”等业务表达映射到已定义指标
实现路径和字段召回类似：关键词扩展 -> Embedding -> Qdrant 相似度检索 -> MetricInfo 去重
"""

import time

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_recall, log_stage
from app.agent.llm import llm_diverse
from app.agent.recall_batch import embed_keywords
from app.agent.recall_fallback import degraded_result
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.deadline import deadline_from
from app.core.log import logger
from app.entities.metric_info import MetricInfo
from app.prompt.prompt_loader import load_prompt


async def recall_metric(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题语义相关的业务指标"""

    writer = runtime.stream_writer
    step = "召回指标信息"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("recall")
        # query 用于让 LLM 生成指标层检索词，keywords 来自上游的通用关键词抽取
        query = state["query"]
        keywords = state["keywords"]
        # 指标召回使用向量检索，需要 Embedding 客户端和指标 Qdrant 仓储配合
        embedding_client = runtime.context["embedding_client"]
        metric_qdrant_repository = runtime.context["metric_qdrant_repository"]

        # 用 LLM 把用户问法扩展成“指标概念”列表，例如“销售总额”可扩展出“GMV”“成交额”
        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_metric_recall"),
            input_variables=["query"],
        )
        # 指标扩展 prompt 要求只输出 JSON 数组，解析后 result 就是 list[str]
        output_parser = JsonOutputParser()
        # LCEL 管道：填充提示词 -> 调用模型 -> 解析 JSON
        # 关键词扩展需要多样性，用 high-temperature 的实例
        chain = prompt | llm_diverse | output_parser

        if deadline.expired():
            logger.warning("召回阶段预算耗尽，跳过指标关键词扩展")
            result = []
        else:
            result = await chain.ainvoke({"query": query})

        # 通用关键词和指标扩展词都参与召回，提升同义指标的命中率
        all_keywords = set(keywords + result)

        # 指标库只有个位数，limit 对它实际影响很小，但阈值必须和字段库分开配：
        # 两个库的点数和文本长度不同，同样 0.6 的严格程度不一样
        recall_config = runtime.context.get("recall_config") or app_config.recall
        metric_recall_config = recall_config.metric

        # 指标库是向量集合，查询词先批量 Embedding，再一次性提交 Qdrant 批量检索
        keyword_embeddings = await embed_keywords(
            embedding_client, list(all_keywords), deadline
        )
        embeddings = [embedding for _keyword, embedding in keyword_embeddings]
        if embeddings and deadline.remaining() <= 0.2:
            logger.warning("召回阶段预算不足，提前结束指标召回")
            embeddings = []
        current_metric_infos_batches: list[list[tuple[MetricInfo, float]]] = []
        if embeddings:
            current_metric_infos_batches = await metric_qdrant_repository.search_batch(
                embeddings,
                score_threshold=metric_recall_config.score_threshold,
                limit=metric_recall_config.limit,
            )

        # 用指标 id 做唯一键，避免多个关键词命中同一个指标时重复写入 state；
        # 同一指标被多次命中时保留分数最高的一次
        metric_info_map: dict[str, tuple[MetricInfo, float]] = {}
        for current_metric_infos in current_metric_infos_batches:
            for metric_info, score in current_metric_infos:
                existing = metric_info_map.get(metric_info.id)
                if existing is None or score > existing[1]:
                    metric_info_map[metric_info.id] = (metric_info, score)

        # 写回 state 的是按分数降序的 (MetricInfo, 分数) 列表，
        # 后续过滤节点不需要关心 Qdrant 原始 point 结构
        retrieved_metric_infos: list[tuple[MetricInfo, float]] = sorted(
            metric_info_map.values(), key=lambda item: item[1], reverse=True
        )
        metric_scores = {
            metric_info.id: score for metric_info, score in retrieved_metric_infos
        }
        log_recall("metric", metric_scores.keys(), metric_scores)
        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_metric_infos": retrieved_metric_infos}
    except Exception as e:
        # 召回失败不中断链路：其它两路的结果仍然有价值。
        # 但降级必须可见，否则用户会在不知情的情况下拿到残缺上下文生成的结果。
        writer({"type": "progress", "step": step, "status": "error"})
        return degraded_result(step, e, "retrieved_metric_infos")
    finally:
        log_stage("recall_metric", time.perf_counter() - started)
