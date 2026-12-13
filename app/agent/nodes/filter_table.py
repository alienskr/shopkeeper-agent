"""
表信息过滤节点

负责在合并后的候选表结构中筛选出当前问题真正需要的表和字段
这里让大模型只返回“保留哪些表和字段”的选择结果，真正的结构裁剪仍由程序完成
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
from app.agent.name_matcher import normalize_json_keys, normalize_name, unmatched_names
from app.agent.state import DataAgentState, TableInfoState
from app.core.deadline import deadline_from
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def filter_table(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据用户问题裁剪候选表结构上下文"""

    writer = runtime.stream_writer
    step = "过滤表信息"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("filter")
        query = state["query"]
        table_infos: list[TableInfoState] = state["table_infos"]

        # 候选为空时直接失败，不必调用模型做过滤。
        # 三路召回全部降级时就是这种情况：模型拿到空候选也只能返回 [],
        # 白花一次 LLM 调用，还会把「召回失败」伪装成「过滤失败」。
        if not table_infos:
            reasons = state.get("degraded_reasons") or []
            hint = f"召回环节降级：{'; '.join(reasons)}" if reasons else "召回结果为空"
            raise ValueError(f"候选表信息为空，无法过滤。{hint}")

        # table_infos 是嵌套结构，转成 YAML 后更适合放进提示词，也保留中文字段说明
        prompt = PromptTemplate(
            template=load_prompt("filter_table_info"),
            input_variables=["query", "table_infos"],
        )
        # filter_table_info prompt 要求模型只输出 JSON 对象：表名 -> 字段名列表
        output_parser = JsonOutputParser()
        # LCEL 管道：填充提示词 -> 调用模型 -> 解析 JSON
        chain = prompt | llm | output_parser

        # 剩余预算不够一次过滤调用时不再发起，直接让请求在上层结束
        deadline.check(0.5, "filter")
        result = await chain.ainvoke(
            {
                "query": query,
                "table_infos": yaml.dump(
                    table_infos, allow_unicode=True, sort_keys=False
                ),
            }
        )
        # 模型输出的大小写、空格、反引号、库名前缀都属于无害偏差，比对前统一归一化
        selected = normalize_json_keys(result)

        # 模型只负责选择，程序根据选择结果从原始 TableInfoState 中裁剪，避免模型重写复杂结构出错
        filtered_table_infos: list[TableInfoState] = []
        matched_tables: set[str] = set()
        matched_columns: set[str] = set()

        for table_info in table_infos:
            table_key = normalize_name(table_info["name"])
            if table_key not in selected:
                continue
            matched_tables.add(table_key)

            # 只保留模型选中的字段，并在归一化后的名字上比对
            kept_columns = [
                column_info
                for column_info in table_info["columns"]
                if normalize_name(column_info["name"]) in selected[table_key]
            ]
            matched_columns.update(
                normalize_name(column_info["name"]) for column_info in kept_columns
            )

            # 必须复制，不能改原对象：table_info 是 state["table_infos"] 里的元素，
            # 直接改 columns 会反向污染 State，并行节点和评测埋点读到的就是被裁剪后的版本
            filtered_table = copy.deepcopy(table_info)
            filtered_table["columns"] = copy.deepcopy(kept_columns)
            filtered_table_infos.append(filtered_table)

        # 模型输出了但没匹配上的名字：字段被静默丢弃时，这条日志是唯一的线索
        unmatched_tables = unmatched_names(set(selected), matched_tables)
        unmatched_columns = unmatched_names(
            {column for columns in selected.values() for column in columns},
            matched_columns,
        )
        if unmatched_tables:
            logger.warning(f"模型输出的表名未能匹配：{sorted(unmatched_tables)}")
        if unmatched_columns:
            logger.warning(f"模型输出的字段名未能匹配：{sorted(unmatched_columns)}")

        # 过滤后为空说明模型的选择结果和候选结构完全对不上。
        # 继续往下走只会让 generate_sql 拿到空上下文生成一条无表信息的 SQL，
        # 错误被推迟到最晚、最贵的执行阶段才暴露，所以在这里直接失败。
        if not filtered_table_infos:
            # 候选本来就是空的时候，根因在召回而不是过滤，
            # 错误信息要指向真正的环节，否则排查会跑偏。
            if not table_infos:
                reasons = state.get("degraded_reasons") or []
                hint = f"召回环节降级：{'; '.join(reasons)}" if reasons else "召回结果为空"
                raise ValueError(f"过滤后无可用表：候选表信息为空，{hint}")

            raise ValueError(
                "过滤后无可用表：模型返回的表和字段与候选结构均未匹配。"
                f"模型输出：{list(selected)}"
            )

        logger.info(
            f"过滤后的表信息：{[filtered_table_info['name'] for filtered_table_info in filtered_table_infos]}"
        )
        writer({"type": "progress", "step": step, "status": "success"})
        return {"table_infos": filtered_table_infos}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
    finally:
        log_stage("filter_table", time.perf_counter() - started)
