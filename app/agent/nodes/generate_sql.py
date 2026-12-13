"""
SQL 生成节点

负责根据用户问题和前面整理出的表结构 指标 日期 数据库环境生成候选 SQL。
本节点只生成 SQL，不做校验和执行，后续会交给 validate_sql 和 run_sql 继续处理。
"""

import time

import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_sql, log_stage
from app.agent.llm import llm
from app.agent.metric_template import build_metric_hints
from app.agent.sql_sanitizer import sanitize_sql
from app.agent.state import DataAgentState
from app.core.deadline import deadline_from
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt


async def generate_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """基于已检索和过滤的上下文生成 SQL"""

    writer = runtime.stream_writer
    step = "生成SQL"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("sql")
        # 这些上下文都由前置节点准备完成，模型只在给定表 字段 指标口径范围内生成 SQL
        table_infos = state["table_infos"]
        metric_infos = state["metric_infos"]
        date_info = state["date_info"]
        db_info = state["db_info"]
        query = state["query"]

        # 结构化指标在这里就算好聚合表达式，提示词里给模型的是 sql_expr 而不是口径描述。
        # 覆盖率日志是第 47 项失败归因的输入，也是判断要不要继续扩 DSL 的依据。
        metric_hints, structured_count, natural_count = build_metric_hints(metric_infos)
        logger.info(
            f"指标口径覆盖率：结构化 {structured_count} 个，自然语言 {natural_count} 个"
        )

        prompt = PromptTemplate(
            template=load_prompt("generate_sql"),
            input_variables=[
                "table_infos",
                "metric_infos",
                "date_info",
                "db_info",
                "query",
            ],
        )
        # SQL 生成节点只需要纯文本 SQL，不能要求模型输出 JSON 或 Markdown 代码块
        output_parser = StrOutputParser()
        chain = prompt | llm | output_parser

        # SQL 生成最耗时，剩余预算不够一次调用时直接结束，不再发起
        deadline.check(1.0, "sql")
        result = await chain.ainvoke(
            {
                # YAML 更适合放进提示词：保留嵌套结构 顺序和中文说明，方便模型理解表字段关系
                "table_infos": yaml.dump(
                    table_infos, allow_unicode=True, sort_keys=False
                ),
                "metric_infos": yaml.dump(
                    metric_hints, allow_unicode=True, sort_keys=False
                ),
                "date_info": yaml.dump(date_info, allow_unicode=True, sort_keys=False),
                "db_info": yaml.dump(db_info, allow_unicode=True, sort_keys=False),
                "query": query,
            }
        )
        # 清洗放在写入点：写进 State 的 sql 必须是干净的，
        # 否则日志、SSE 推送和 checkpoint 里都会带着 markdown 包裹。
        sql = sanitize_sql(result)
        logger.info(f"生成的SQL：{sql}")
        # 结构化采集：失败样本回流需要能按 request_id 拿到这次生成的 SQL
        log_sql(sql, "generate")
        writer({"type": "progress", "step": step, "status": "success"})
        return {"sql": sql}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
    finally:
        log_stage("generate_sql", time.perf_counter() - started)
