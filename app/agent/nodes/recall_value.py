"""
字段取值召回节点

负责从字段值全文索引中召回候选取值
当用户问题里出现店铺名 类目名 地区名等业务值时，这一步可以帮助定位真实字段和值
实现路径和字段/指标召回不同：关键词扩展 -> Elasticsearch 全文检索 -> ValueInfo 去重
"""

import time

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_recall, log_stage
from app.agent.llm import llm_diverse
from app.agent.recall_fallback import degraded_result
from app.agent.state import DataAgentState
from app.conf.app_config import app_config
from app.core.deadline import deadline_from
from app.core.log import logger
from app.entities.value_info import ValueInfo
from app.prompt.prompt_loader import load_prompt


async def recall_value(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """召回和用户问题相关的字段取值"""

    writer = runtime.stream_writer
    step = "召回字段取值"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("recall")
        # query 用于让 LLM 生成字段值层面的检索词，keywords 来自上游通用关键词抽取
        query = state["query"]
        keywords = state["keywords"]
        # 字段取值更关注真实文本命中，因此这里走 Elasticsearch，而不是向量检索
        value_es_repository = runtime.context["value_es_repository"]

        # 用 LLM 把用户问法扩展成“可能出现在字段值里的词”
        # 例如“华北地区”可以补充出“华北”，避免 SQL 条件值和真实存储值不一致
        prompt = PromptTemplate(
            template=load_prompt("extend_keywords_for_value_recall"),
            input_variables=["query"],
        )
        # 字段值扩展 prompt 要求只输出 JSON 数组，解析后 result 就是 list[str]
        output_parser = JsonOutputParser()
        # LCEL 管道：填充提示词 -> 调用模型 -> 解析 JSON
        # 关键词扩展需要多样性，用 high-temperature 的实例
        chain = prompt | llm_diverse | output_parser

        if deadline.expired():
            logger.warning("召回阶段预算耗尽，跳过取值关键词扩展")
            result = []
        else:
            result = await chain.ainvoke({"query": query})

        # 通用关键词和字段值扩展词一起检索 ES，尽量提高真实取值召回率
        all_keywords = set(keywords + result)

        # ES 的分数是 BM25，没有固定上下界，用相对 top_score 的比例过滤：
        # 同一阈值在索引规模和词频变化时严格程度不同，不能沿用 Qdrant 的绝对阈值
        recall_config = runtime.context.get("recall_config") or app_config.recall
        value_recall_config = recall_config.value

        # 用 ValueInfo.id 去重，避免多个关键词命中同一条字段值记录；
        # 同一条记录被多次命中时保留 BM25 分数最高的一次
        value_infos_map: dict[str, tuple[ValueInfo, float]] = {}
        for keyword in all_keywords:
            # 阶段预算不够一次 ES 检索时提前收尾，已召回的结果保留
            if deadline.remaining() <= 0.1:
                logger.warning("召回阶段预算不足，提前结束取值召回")
                break
            current_value_infos: list[
                tuple[ValueInfo, float]
            ] = await value_es_repository.search(
                keyword,
                relative_threshold=value_recall_config.relative_threshold,
                limit=value_recall_config.limit,
            )
            for current_value_info, score in current_value_infos:
                existing = value_infos_map.get(current_value_info.id)
                if existing is None or score > existing[1]:
                    value_infos_map[current_value_info.id] = (
                        current_value_info,
                        score,
                    )

        # 写回 state 的是按 BM25 分数降序的 (ValueInfo, 分数) 列表，
        # 后续合并节点再决定如何组织上下文
        retrieved_value_infos: list[tuple[ValueInfo, float]] = sorted(
            value_infos_map.values(), key=lambda item: item[1], reverse=True
        )
        # 取值召回的 id 是「字段 id + 值」的复合 key，直接用 entity.id 记
        value_scores = {
            value_info.id: score for value_info, score in retrieved_value_infos
        }
        log_recall("value", value_scores.keys(), value_scores)
        writer({"type": "progress", "step": step, "status": "success"})
        return {"retrieved_value_infos": retrieved_value_infos}
    except Exception as e:
        # 召回失败不中断链路：其它两路的结果仍然有价值。
        # 但降级必须可见，否则用户会在不知情的情况下拿到残缺上下文生成的结果。
        writer({"type": "progress", "step": step, "status": "error"})
        return degraded_result(step, e, "retrieved_value_infos")
    finally:
        log_stage("recall_value", time.perf_counter() - started)
