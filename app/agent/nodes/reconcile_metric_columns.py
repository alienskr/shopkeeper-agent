"""
指标字段对账节点

filter_table 和 filter_metric 并行执行，互相看不见对方的结果。
filter_table 可能把某个指标依赖的字段当成「这次用不到」剔掉，
而 filter_metric 同时保留了这个指标 —— generate_sql 就会拿到
有口径定义但没有对应字段的上下文。

这个节点在生成 SQL 之前做一次对账，把缺失的字段从候选池补回来。
放在 add_extra_context 之后、generate_sql 之前：
- 两个 filter 都已经结束，能同时看到最终结果
- 补回的动作对模型完全透明，prompt 里看到的就是补齐后的结构
"""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.metric_reconcile import reconcile_metric_columns
from app.agent.state import DataAgentState
from app.core.log import logger


async def reconcile_metric_columns_node(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """把指标依赖字段补回过滤后的表上下文"""

    writer = runtime.stream_writer
    step = "对账指标字段"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        table_infos = state["table_infos"]
        metric_infos = state["metric_infos"]
        candidate_table_infos = state["candidate_table_infos"]

        reconciled, restored_ids = reconcile_metric_columns(
            table_infos, metric_infos, candidate_table_infos
        )

        if restored_ids:
            logger.warning(
                f"指标依赖字段被过滤剔除，已补回 {len(restored_ids)} 个：{restored_ids}"
            )
        else:
            logger.info("指标依赖字段与过滤结果一致，无需补回")

        writer({"type": "progress", "step": step, "status": "success"})
        return {"table_infos": reconciled}

    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
