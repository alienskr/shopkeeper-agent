"""
指标信息过滤节点

负责从合并后的候选指标中筛选出当前问题真正需要的指标
过滤后的指标会进入 SQL 生成上下文，帮助模型遵循正确的业务口径
"""

import copy
import time

import yaml
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_stage
from app.agent.llm import llm
from app.agent.name_matcher import normalize_json_list, normalize_name, unmatched_names
from app.agent.state import DataAgentState, MetricInfoState
from app.core.deadline import deadline_from
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def filter_metric(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据用户问题裁剪候选指标上下文"""

    writer = runtime.stream_writer
    step = "过滤指标信息"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("filter")
        query = state["query"]
        metric_infos: list[MetricInfoState] = state["metric_infos"]

        # metric_infos 转成 YAML 后作为候选项交给模型，模型只需要返回被选中的指标名称
        prompt = PromptTemplate(
            template=load_prompt("filter_metric_info"),
            input_variables=["query", "metric_infos"],
        )
        # filter_metric_info prompt 要求模型只输出 JSON 数组
        output_parser = JsonOutputParser()
        # LCEL 管道：填充提示词 -> 调用模型 -> 解析 JSON
        chain = prompt | llm | output_parser

        # 剩余预算不够一次过滤调用时不再发起
        deadline.check(0.5, "filter")
        result = await chain.ainvoke(
            {
                "query": query,
                "metric_infos": yaml.dump(
                    metric_infos, allow_unicode=True, sort_keys=False
                ),
            }
        )
        # 模型输出的大小写、空格等偏差在比对前统一归一化
        selected = set(normalize_json_list(result))

        # 用模型返回的指标名称过滤原始结构，保留描述 依赖字段 别名等完整上下文。
        # 每个指标都复制一份：返回的元素如果还是 state 里的原 dict，
        # 下游任何修改都会反向污染 State。
        filtered_metric_infos = [
            copy.deepcopy(metric_info)
            for metric_info in metric_infos
            if normalize_name(metric_info["name"]) in selected
        ]

        matched = {normalize_name(metric_info["name"]) for metric_info in filtered_metric_infos}
        missing = unmatched_names(selected, matched)
        if missing:
            logger.warning(f"模型输出的指标名未能匹配：{sorted(missing)}")

        # 注意：返回空数组是合法结果，表示这个问题不需要任何指标，
        # 不能像 filter_table 那样当成错误处理。
        logger.info(
            f"过滤后的指标信息：{[filtered_metric_info['name'] for filtered_metric_info in filtered_metric_infos]}"
        )

        writer({"type": "progress", "step": step, "status": "success"})
        return {"metric_infos": filtered_metric_infos}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
    finally:
        log_stage("filter_metric", time.perf_counter() - started)
