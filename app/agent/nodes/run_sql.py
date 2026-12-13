"""
SQL 执行节点

负责执行最终 SQL，并记录查询结果。
它是当前 SQL 闭环的结束节点，执行完成后流程进入 END。
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_exec, log_outcome
from app.agent.sql_auditor import UnsafeSQLError, audit_sql
from app.agent.sql_guard import check_result, ensure_limit
from app.agent.sql_sanitizer import sanitize_sql
from app.agent.state import DataAgentState
from app.core.log import logger


async def run_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """执行 SQL 并产出最终问数结果"""

    writer = runtime.stream_writer
    step = "执行SQL"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        # 校验重试预算用完时，validate_sql 会写入 failure_message。
        # 这时 sql 仍然是一条已知会失败的语句，不能再拿去执行，
        # 直接把失败结论透出，前端能明确知道这次没有拿到结果。
        failure_message = state.get("failure_message")
        if failure_message:
            logger.error(f"{step} 跳过：{failure_message}")
            log_outcome(success=False, failure=failure_message)
            writer({"type": "progress", "step": step, "status": "error"})
            writer({"type": "error", "message": failure_message})
            return {}

        # 这里拿到的可能是 generate_sql 直接通过校验的 SQL，也可能是 correct_sql 覆盖后的 SQL
        sql = state["sql"]
        dw_mysql_repository = runtime.context["dw_mysql_repository"]

        # 最后一道闸：写入点已经清洗过，这里再兜一次。
        # 以后如果新增了直接产出 SQL 的节点，或者图结构改了绕过写入点，
        # 这一步能保证带 markdown 包裹的语句不会真的发给数据库。
        sql = sanitize_sql(sql)

        # 执行前再审一次。validate_sql 已经审过，这里是从「唯一执行入口」出发的兜底：
        # 不管 SQL 从哪条路径来，落到真正执行数据库的这一步都必须只读。
        try:
            audit_sql(sql)
        except UnsafeSQLError as e:
            logger.error(f"{step} 拒绝执行：{e}")
            log_outcome(success=False, failure=f"安全审计拒绝：{e}")
            writer({"type": "progress", "step": step, "status": "error"})
            writer({"type": "error", "message": f"SQL 未通过安全审计：{e}"})
            return {}

        # 执行前兜底：模型漏写 limit 时补上，避免一次返回全表
        guarded_sql = ensure_limit(sql)
        if guarded_sql != sql:
            logger.info(f"SQL 未指定 limit，已补兜底 limit：{guarded_sql}")

        # 真实数据库访问统一封装在仓储层，节点只负责从状态取 SQL 并触发执行
        result = await dw_mysql_repository.run(guarded_sql)
        logger.info(f"SQL执行结果：{result}")
        # 采集点只记行数，不重复记全量数据（上一行已经记了，用于人工排查）
        log_exec(len(result))

        writer({"type": "progress", "step": step, "status": "success"})

        # 降级提示必须和结果一起发出。用户看到数字的同时也应该知道
        # 这个数字是在哪几路召回失败的残缺上下文上生成的 ——
        # 失败用户会重试，降级用户会拿着错数字做决策，后者更危险。
        if state.get("degraded"):
            reasons = state.get("degraded_reasons") or []
            message = (
                "本次结果在部分召回失败的情况下生成，可能存在字段或过滤条件遗漏，请谨慎使用。"
                f"降级环节：{'; '.join(reasons)}"
            )
            logger.warning(f"链路降级：{message}")
            writer({"type": "warning", "message": message})

        # 执行后校验：空结果和量级异常属于「看起来成功、实际不可用」，
        # 必须单独透出提示，不能把一张空表或离谱数字当成正常结果返回。
        warning = check_result(result)
        if warning:
            logger.warning(f"结果合理性校验未通过：{warning}")
            # 查询本身执行成功了，但结果不可用。outcome 记 False 并带上原因：
            # 这是失败样本回流最该关注的类别 —— 用户看到的是一个有模有样的错答案
            log_outcome(
                success=False,
                degraded=bool(state.get("degraded")),
                failure=f"结果合理性校验未通过：{warning}",
            )
            writer({"type": "warning", "message": warning})
            writer({"type": "result", "data": result})
            return {}

        log_outcome(success=True, degraded=bool(state.get("degraded")))
        writer({"type": "result", "data": result})

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        log_outcome(success=False, failure=f"{type(e).__name__}: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
