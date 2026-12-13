"""
SQL 校验节点

负责在真正执行查询前，用数据库解析一次生成的 SQ
校验结果不在这里决定流程走向，而是通过 state["error"] 交给 graph.py 的条件边判断
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.sql_auditor import UnsafeSQLError, audit_sql
from app.agent.state import DataAgentState
from app.core.log import logger
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository

# 一条 SQL 最多修正几次。超过之后不再循环，直接把失败结论带出去
MAX_RETRY_COUNT = 3


async def validate_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """校验 SQL，并返回 error 字段控制后续条件分支"""

    writer = runtime.stream_writer
    step = "校验SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        # 读取 generate_sql 或 correct_sql 写入状态的候选 SQL
        sql = state["sql"]

        # SQL 可用性必须交给真实数仓判断，这里从运行时上下文取 DW Repository
        dw_mysql_repository: DWMySQLRepository = runtime.context["dw_mysql_repository"]

        # 安全审计必须在 EXPLAIN 之前：MySQL 5.6+ 的 EXPLAIN 支持写操作，
        # `explain delete from t` 能通过解析，随后 run_sql 就会真的删数据。
        # 这里拦不住的话，校验阶段反而变成了给写操作发通行证。
        try:
            audit_sql(sql)
        except UnsafeSQLError as e:
            logger.error(f"SQL 安全审计未通过：{e}")
            writer({"type": "progress", "step": step, "status": "success"})
            # 安全问题和语法问题走同一个失败分支，但不再进入 correct_sql 重试：
            # 一条被判定为写操作的 SQL 重试三次也不会变成查询，只会白烧 LLM 调用。
            message = f"SQL 未通过安全审计，已拒绝执行：{e}"
            return {"error": str(e), "failure_message": message}

        try:
            # validate 内部使用 explain <sql>，只关心数据库能否成功解析这条 SQL
            await dw_mysql_repository.validate(sql)
            writer({"type": "progress", "step": step, "status": "success"})
            logger.info("SQL语法正确")
            return {"error": None}
        except Exception as e:
            # 不抛出异常中断图执行，而是把错误写入状态，供条件分支进入 correct_sql
            retry_count = state.get("retry_count", 0)
            logger.info(f"SQL语法错误（第 {retry_count + 1} 次校验失败）：{e}")
            writer({"type": "progress", "step": step, "status": "success"})

            if retry_count >= MAX_RETRY_COUNT:
                # 重试预算已用完。继续循环只会反复调用 LLM，且每次输出都在波动，
                # 所以这里落一个明确的失败结论，由 run_sql 直接把它透出给前端
                message = (
                    f"SQL 校验失败，已修正 {retry_count} 次仍未通过，停止重试。"
                    f"最后一次错误：{e}"
                )
                logger.error(message)
                return {"error": str(e), "failure_message": message}

            return {"error": str(e)}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
