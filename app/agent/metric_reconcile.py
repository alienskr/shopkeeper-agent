"""
指标字段对账

filter_table 和 filter_metric 是并行分支，互相看不见对方的结果：
- filter_table 可能判定某字段「这次用不到」而剔除
- filter_metric 同时判定某指标「这次需要的」，而这个指标依赖被剔除的字段
- 结果：generate_sql 拿到指标口径，但表结构里没有对应字段

第 30 项给出的是「在过滤阶段的软约束」，第 42 项给出的是「生成前的硬保证」。
这里实现后者：generate_sql 之前做一次对账，把指标依赖字段补回 table_infos。

为什么不改成串行：filter_table 依赖 filter_metric 的输出会让 LLM 往返次数不变，
但失去并行；而真正的问题是「口径的严格性高于上下文成本」，
用程序补齐比让模型重新考虑更可靠。

这里只补字段，不删字段：模型判定的「不需要」可能对，但指标依赖字段是确定的。
补回来最差只是多几个字段，少了却会让口径失效。
"""

from app.agent.state import ColumnInfoState, MetricInfoState, TableInfoState
from app.core.log import logger


def reconcile_metric_columns(
    table_infos: list[TableInfoState],
    metric_infos: list[MetricInfoState],
    candidate_table_infos: list[TableInfoState],
) -> tuple[list[TableInfoState], list[str]]:
    """把指标依赖字段补回 table_infos

    参数：
    - table_infos：filter_table 裁剪后的最终上下文
    - metric_infos：filter_metric 保留的指标
    - candidate_table_infos：过滤前的候选池，字段被剔掉时从这里找回来

    返回：(补齐后的 table_infos, 补回的字段 id 列表)
    补回明细要记日志，否则「补了多少次」这个数据就丢了 —— 它是第 47 项失败归因的输入。
    """
    required_ids: list[str] = []
    for metric_info in metric_infos:
        for column_id in metric_info.get("relevant_columns") or []:
            if column_id not in required_ids:
                required_ids.append(column_id)

    if not required_ids:
        return table_infos, []

    # 当前上下文里已有的字段 id
    present_ids = {
        column_info["id"]
        for table_info in table_infos
        for column_info in table_info["columns"]
    }
    missing_ids = [cid for cid in required_ids if cid not in present_ids]
    if not missing_ids:
        return table_infos, []

    # 从候选池里找被剔掉的字段。候选池是 merge_retrieved_info 的输出，
    # 一定能覆盖所有 relevant_columns —— 那里已经按 id 从 MySQL 补过。
    candidate_columns: dict[str, ColumnInfoState] = {}
    candidate_table_by_column: dict[str, str] = {}
    for table_info in candidate_table_infos:
        for column_info in table_info["columns"]:
            candidate_columns[column_info["id"]] = column_info
            candidate_table_by_column[column_info["id"]] = table_info["name"]

    # table_infos 是 TypedDict 列表，直接改会污染 state 的原对象，
    # 先整体复制一层结构再补
    reconciled: list[TableInfoState] = [
        TableInfoState(
            name=table_info["name"],
            role=table_info["role"],
            description=table_info["description"],
            columns=list(table_info["columns"]),
        )
        for table_info in table_infos
    ]
    table_index = {table_info["name"]: table_info for table_info in reconciled}

    restored_ids: list[str] = []
    for column_id in missing_ids:
        restored_column = candidate_columns.get(column_id)
        if restored_column is None:
            # 候选池里也没有，说明 merge 阶段就没拿到这个字段
            # （配置错误或元数据不同步，第 40 项已经拦过一遍）
            logger.warning(f"指标依赖字段 {column_id} 在候选池中也不存在，无法补回")
            continue

        table_name = candidate_table_by_column[column_id]
        target_table = table_index.get(table_name)
        if target_table is None:
            # 整张表都被 filter_table 剔掉了，需要把表也补回来。
            # 从候选池里取原始表结构，只保留被需要的字段，
            # 其余字段仍然尊重过滤结果。
            candidate_table = next(
                (t for t in candidate_table_infos if t["name"] == table_name), None
            )
            if candidate_table is None:
                logger.warning(f"字段 {column_id} 所属表 {table_name} 无法补回")
                continue
            target_table = TableInfoState(
                name=candidate_table["name"],
                role=candidate_table["role"],
                description=candidate_table["description"],
                columns=[],
            )
            reconciled.append(target_table)
            table_index[table_name] = target_table

        target_table["columns"].append(restored_column)
        restored_ids.append(column_id)

    if restored_ids:
        logger.warning(f"指标依赖字段被 filter_table 剔除，已补回：{restored_ids}")

    return reconciled, restored_ids
