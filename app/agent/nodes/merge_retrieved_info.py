"""
召回信息合并节点

负责把字段 字段取值和指标三路召回结果聚合成统一上下文
这一层会补齐指标依赖字段 字段真实取值 主外键字段和表信息
后续过滤节点不再关心信息来自哪个检索分支，只处理合并后的表上下文和指标上下文
"""

import os

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_merged
from app.agent.implicit_columns import (
    IMPLICIT_ROLES,
    TIME_TABLE_NAMES,
    collect_missing,
    log_added,
)
from app.agent.state import (
    ColumnInfoState,
    DataAgentState,
    MetricInfoState,
    TableInfoState,
)
from app.core.log import logger
from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.entities.value_info import ValueInfo


async def merge_retrieved_info(
    state: DataAgentState, runtime: Runtime[DataAgentContext]
):
    """合并召回结果，并输出 SQL 生成前的候选表信息和指标信息"""

    writer = runtime.stream_writer
    step = "合并召回信息"
    writer({"type": "progress", "step": step, "status": "running"})

    try:
        retrieved_column_infos: list[tuple[ColumnInfo, float]] = state[
            "retrieved_column_infos"
        ]
        retrieved_metric_infos: list[tuple[MetricInfo, float]] = state[
            "retrieved_metric_infos"
        ]
        retrieved_value_infos: list[tuple[ValueInfo, float]] = state[
            "retrieved_value_infos"
        ]

        meta_mysql_repository = runtime.context["meta_mysql_repository"]

        # 本节点的主线是：
        # 字段召回 + 指标依赖字段 + 字段真实取值 + 主外键补齐
        # -> table_infos / metric_infos，交给后续过滤和 SQL 生成节点继续使用。

        # 1. 以 column_id 为 key 合并字段信息
        # 三路召回可能命中同一个字段，用 dict 可以自然去重；
        # 后续指标依赖字段和字段取值也都通过 column_id 合并进来。
        # column_scores 只记录向量字段召回给出的分数，后续补齐字段没有分数
        retrieved_column_infos_map: dict[str, ColumnInfo] = {}
        column_scores: dict[str, float] = {}
        for retrieved_column_info, score in retrieved_column_infos:
            existing_score = column_scores.get(retrieved_column_info.id)
            if existing_score is None or score > existing_score:
                retrieved_column_infos_map[retrieved_column_info.id] = (
                    retrieved_column_info
                )
                column_scores[retrieved_column_info.id] = score

        # 2. 收集指标依赖和字段取值命中里尚未出现在候选 map 中的字段 id，
        # 一次性从 Meta MySQL 查回，避免逐字段查询造成 N+1。
        missing_column_ids: list[str] = []
        for retrieved_metric_info, _metric_score in retrieved_metric_infos:
            for relevant_column in retrieved_metric_info.relevant_columns:
                if (
                    relevant_column not in retrieved_column_infos_map
                    and relevant_column not in missing_column_ids
                ):
                    missing_column_ids.append(relevant_column)
        for retrieved_value_info, _value_score in retrieved_value_infos:
            column_id = retrieved_value_info.column_id
            if (
                column_id not in retrieved_column_infos_map
                and column_id not in missing_column_ids
            ):
                missing_column_ids.append(column_id)

        extra_column_infos = await meta_mysql_repository.get_column_infos_by_ids(
            missing_column_ids
        )
        extra_column_infos_map = {
            column_info.id: column_info for column_info in extra_column_infos
        }

        # 2.1 补齐指标依赖字段
        # 指标告诉模型“怎么算”，但生成 SQL 还需要知道指标依赖哪些真实字段。
        # 如果相关字段没有被字段召回命中，就从 Meta MySQL 里按 id 查出来补进上下文。
        for retrieved_metric_info, _metric_score in retrieved_metric_infos:
            for relevant_column in retrieved_metric_info.relevant_columns:
                if relevant_column not in retrieved_column_infos_map:
                    # 配置里写了不存在的字段、或索引和元数据不同步时拿不到实体。
                    # 这里跳过并告警，不能把 None 塞进 map，否则后面 table_id / examples 上会 AttributeError。
                    column_info: ColumnInfo | None = extra_column_infos_map.get(
                        relevant_column
                    )
                    if column_info is None:
                        logger.warning(
                            f"指标 {retrieved_metric_info.name} 依赖的字段 "
                            f"{relevant_column} 在元数据库中不存在，已跳过"
                        )
                        continue
                    retrieved_column_infos_map[relevant_column] = column_info

        # 3. 收集字段取值召回命中的真实值
        # 字段取值召回命中的是 column_id + value，例如 dim_region.region_name.华北。
        # 这些值单独存进 retrieved_values，不混进 examples：
        # examples 是构建时抽样的静态样本，retrieved_values 是「用户这次提到的值
        # 确实存在于这个字段」，两者语义不同，混在一起会让模型分不清哪个更可信。
        retrieved_values_map: dict[str, list] = {}
        # retrieved_value_infos 已在取值召回节点按 BM25 分数降序，同一字段的
        # 取值按遇到顺序追加即保持高相关在前
        for retrieved_value_info, _value_score in retrieved_value_infos:
            value = retrieved_value_info.value
            column_id = retrieved_value_info.column_id
            if column_id not in retrieved_column_infos_map:
                # 同上：ES 里的 column_id 在元数据库中不存在时跳过，
                # 不能让 None 进入后续的 .examples 访问。
                value_column_info: ColumnInfo | None = extra_column_infos_map.get(
                    column_id
                )
                if value_column_info is None:
                    logger.warning(
                        f"字段取值命中的 column_id={column_id} 在元数据库中不存在，已跳过"
                    )
                    continue
                retrieved_column_infos_map[column_id] = value_column_info

            # 去重但保持召回顺序。这里不再原地修改 ColumnInfo.examples，
            # 那个 list 是从 Qdrant payload 反序列化来的，改它会污染召回结果。
            values = retrieved_values_map.setdefault(column_id, [])
            if value not in values:
                values.append(value)

        # 4. 按表组织字段上下文
        # SQL 生成提示词通常按“表 -> 字段列表”的方式描述结构，
        # 所以这里先把分散的字段按 table_id 归到各自所属表下面。
        table_to_columns_map: dict[str, list[ColumnInfo]] = {}
        # 先按召回分数降序排列所有字段，再按表分组。这样表内高相关字段在前，
        # 表之间由各表最高分字段决定先后，进 filter / generate_sql 的 prompt
        # 顺序才和问题相关性一致。
        # 指标依赖、取值命中的字段、主外键、确定性补齐字段没有向量召回分数，
        # 用 -inf 排在召回字段之后；同分时稳定排序保留原有相对顺序。
        ordered_columns = sorted(
            retrieved_column_infos_map.values(),
            key=lambda column_info: column_scores.get(column_info.id, float("-inf")),
            reverse=True,
        )
        for column_info in ordered_columns:
            table_id = column_info.table_id
            if table_id not in table_to_columns_map:
                table_to_columns_map[table_id] = []
            table_to_columns_map[table_id].append(column_info)

        # 5. 补齐主外键字段
        # 主外键通常不会出现在用户问题里，单靠向量召回容易漏掉；
        # 但多表查询的 Join 路径必须依赖它们，所以每张候选表都要兜底补齐。
        key_columns_by_table: dict[str, list[ColumnInfo]] = {}
        if table_to_columns_map:
            key_columns = await meta_mysql_repository.get_key_columns_by_table_ids(
                list(table_to_columns_map.keys())
            )
            for key_column in key_columns:
                key_columns_by_table.setdefault(key_column.table_id, []).append(
                    key_column
                )
        for table_id, column_infos in table_to_columns_map.items():
            column_ids = {column_info.id for column_info in column_infos}
            for key_column in key_columns_by_table.get(table_id, []):
                if key_column.id not in column_ids:
                    column_infos.append(key_column)

        # 5.5 确定性补齐 measure 和时间列（第 26 项档 1）
        # 召回单向推进，漏掉的字段后面没人回头发现。这两类字段数量可控、
        # 漏掉的代价远大于多带的代价，所以不判定「这次是否需要」，直接补齐。
        # 补的是候选池输入，仍然要经过 filter_table，模型仍可剔除。
        #
        # DISABLE_IMPLICIT_COLUMNS=1 用于 A/B 对比，线上不带这个变量。
        if os.getenv("DISABLE_IMPLICIT_COLUMNS") == "1":
            implicit_columns = []
        else:
            # role=measure 按角色查
            implicit_columns = await meta_mysql_repository.get_columns_by_roles(
                table_ids=list(table_to_columns_map.keys()),
                roles=IMPLICIT_ROLES,
            )
            # 时间维表按表名识别：dim_date 整表都是时间语义，
            # 其中 year/month/quarter/day 的 role 是 dimension，不在 measure 里，
            # 且这些列 sync=false，向量召回和 ES 取值都很难命中
            time_table_ids = [
                table_id
                for table_id in table_to_columns_map
                if table_id in TIME_TABLE_NAMES
            ]
            if time_table_ids:
                time_columns = await meta_mysql_repository.get_columns_by_roles(
                    table_ids=time_table_ids,
                    roles=("dimension",),
                )
                implicit_columns.extend(time_columns)

        added_columns = collect_missing(table_to_columns_map, implicit_columns)
        for column_info in added_columns:
            table_to_columns_map.setdefault(column_info.table_id, []).append(
                column_info
            )
        log_added(added_columns)

        # 6. 生成表结构上下文
        # 数据库实体里可能包含入库和索引用字段，传给模型前只保留必要信息，
        # 让后续过滤和 SQL 生成节点面对的是更稳定的 TableInfoState 结构。
        table_ids = list(table_to_columns_map.keys())
        table_infos_by_id = {
            table_info.id: table_info
            for table_info in await meta_mysql_repository.get_table_infos_by_ids(
                table_ids
            )
        }
        table_infos: list[TableInfoState] = []
        for table_id, column_infos in table_to_columns_map.items():
            # 表已经从元数据库删掉但字段还残留时拿不到实体，跳过并告警，
            # 让其它表的上下文继续走，不因为一张脏表丢掉整次召回。
            table_info: TableInfo | None = table_infos_by_id.get(table_id)
            if table_info is None:
                logger.warning(f"表 {table_id} 在元数据库中不存在，其字段上下文已跳过")
                continue
            columns = [
                ColumnInfoState(
                    # id 是「表名.字段名」，指标依赖字段和 filter 对账都以它为唯一键
                    id=column_info.id,
                    name=column_info.name,
                    type=column_info.type,
                    role=column_info.role,
                    # 静态示例来自构建时的抽样，复制一份避免下游修改污染召回结果
                    examples=list(column_info.examples or []),
                    # 动态取值只在这条字段被 ES 命中时才有，没有就是空列表
                    retrieved_values=list(retrieved_values_map.get(column_info.id, [])),
                    description=column_info.description,
                    alias=column_info.alias,
                )
                for column_info in column_infos
            ]
            table_info_state = TableInfoState(
                name=table_info.name,
                role=table_info.role,
                description=table_info.description,
                columns=columns,
            )
            table_infos.append(table_info_state)

        # 7. 生成指标上下文
        # 指标上下文保留名称 描述 别名和依赖字段，足够让模型理解业务口径。
        # 结构化口径（type / expr / filters）一并带过去，供生成前判定能否走模板。
        # 指标同样按分数降序进入提示词上下文
        ordered_metric_infos = sorted(
            retrieved_metric_infos, key=lambda item: item[1], reverse=True
        )
        metric_infos: list[MetricInfoState] = [
            MetricInfoState(
                name=retrieved_metric_info.name,
                description=retrieved_metric_info.description,
                relevant_columns=retrieved_metric_info.relevant_columns,
                alias=retrieved_metric_info.alias,
                type=retrieved_metric_info.type,
                expr=retrieved_metric_info.expr,
                filters=retrieved_metric_info.filters,
            )
            for retrieved_metric_info, _metric_score in ordered_metric_infos
        ]

        logger.info(
            f"合并后的表信息：{[table_info['name'] for table_info in table_infos]}"
        )
        logger.info(
            f"合并后的指标信息：{[metric_info['name'] for metric_info in metric_infos]}"
        )

        # 召回率的口径定在这个位置：主外键已补齐、filter 还没裁剪。
        # 用 recall_column 的原始输出算会漏 join 键，用 filter 之后的结果算
        # 衡量的是模型判断能力而不是召回能力。
        log_merged(
            columns=(
                column_info["id"]
                for table_info in table_infos
                for column_info in table_info["columns"]
            ),
            tables=(table_info["name"] for table_info in table_infos),
        )

        writer({"type": "progress", "step": step, "status": "success"})
        return {
            "table_infos": table_infos,
            # 过滤前的完整候选池。table_infos 会被 filter_table 原地裁剪成新列表，
            # 这里再存一份完整副本留给对账节点找回被误剔的指标依赖字段。
            "candidate_table_infos": table_infos,
            "metric_infos": metric_infos,
        }
    except Exception as e:
        logger.error(f"{step} failed: {e}")
        writer({"type": "progress", "step": step, "status": "error"})
        raise
