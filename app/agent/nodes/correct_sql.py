"""
SQL 修正节点

负责在 SQL 校验失败后，结合原问题 原 SQL 数据库错误和完整上下文做最小必要修正
只有 validate_sql 写入错误信息时，LangGraph 才会进入这个分支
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


async def correct_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """根据校验错误修正 SQL"""

    writer = runtime.stream_writer
    step = "校正SQL"
    writer({"type": "progress", "step": step, "status": "running"})
    started = time.perf_counter()
    deadline = deadline_from(runtime.context)

    try:
        deadline.begin_stage("sql")
        # 校正 SQL 仍然需要完整上下文，避免模型只根据报错修语法却改丢业务语义
        table_infos = state["table_infos"]
        metric_infos = state["metric_infos"]
        date_info = state["date_info"]
        db_info = state["db_info"]
        query = state["query"]

        # sql 是待修正的候选 SQL，error 是数据库 explain 返回的具体错误信息
        sql = state["sql"]
        error = state["error"]

        # 校正时也必须给同样的结构化表达式：
        # 如果校正路径退回自然语言口径，模型可能把对的聚合函数改错。
        metric_hints, _, _ = build_metric_hints(metric_infos)

        prompt = PromptTemplate(
            template=load_prompt("correct_sql"),
            input_variables=[
                "table_infos",
                "metric_infos",
                "date_info",
                "db_info",
                "query",
                "sql",
                "error",
            ],
        )
        # 修正后的输出仍然是一条纯 SQL 文本，用来覆盖 state["sql"]
        output_parser = StrOutputParser()
        chain = prompt | llm | output_parser

        # 每次修正都是一次 LLM 调用，剩余预算不够就不再修，直接失败
        deadline.check(1.0, "sql")
        result = await chain.ainvoke(
            {
                # 与生成节点保持一致，用 YAML 向模型提供稳定 可读的结构化上下文
                "table_infos": yaml.dump(
                    table_infos, allow_unicode=True, sort_keys=False
                ),
                "metric_infos": yaml.dump(
                    metric_hints, allow_unicode=True, sort_keys=False
                ),
                "date_info": yaml.dump(date_info, allow_unicode=True, sort_keys=False),
                "db_info": yaml.dump(db_info, allow_unicode=True, sort_keys=False),
                "query": query,
                "sql": sql,
                "error": error,
            }
        )

        # 修正结果同样在写入点清洗，保证 State 里的 sql 始终可用
        sql = sanitize_sql(result)
        logger.info(f"校正后的SQL：{sql}")
        # 按 stage 区分首次生成和校正：失败归因时要能看出
        # 是模型一开始就写错，还是校正之后仍然错
        log_sql(sql, "correct")
        writer({"type": "progress", "step": step, "status": "success"})
        # 修正次数在这里累加，validate_sql 靠它判断是否已经用完了重试预算
        return {"sql": sql, "retry_count": state.get("retry_count", 0) + 1}
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
    finally:
        log_stage("correct_sql", time.perf_counter() - started)
