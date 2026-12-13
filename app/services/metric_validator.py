"""
指标配置一致性校验

在写入 MySQL 和 Qdrant 之前检查指标配置本身是否可信。
第 39 项修的是一处具体错误（AOV 指向数量字段），这个模块要解决的是
「这类错误为什么能一路静默传播到线上」——因为构建阶段从来没人检查配置。

三个子项：
a) 字段存在性   —— relevant_columns 里的 id 必须真实存在
b) 语义一致性   —— 描述说「金额」时，依赖字段不能全是数量字段
c) 别名冲突     —— 指标别名之间、以及指标别名与字段别名之间不能重叠
d) 结构化口径   —— type / expr / filters 必须自洽，expr 必须是真实字段 id

失败策略：
- a) 硬失败：拼错的字段名不可能碰巧正确
- b) 可豁免：关键词是启发式规则，存在正当例外，但豁免必须写原因
- c) 硬失败：别名冲突必然导致召回歧义，没有正确行为可选
- d) 硬失败：写错的聚合表达式会直接拼进 SQL

三个检查都是纯函数，只读入参，不查库、不写日志，方便单测。
问题统一收集后一次性抛出，改配置时一次能看到全部错误。
"""

from app.conf.meta_config import MetricConfig
from app.entities.column_info import ColumnInfo

# 描述里出现这些词，认为指标在讲「金额」
AMOUNT_KEYWORDS = ("金额", "销售额", "收入", "成交额", "GMV")
# 描述里出现这些词，认为指标在讲「数量」
QUANTITY_KEYWORDS = ("数量", "件数", "销量")

# 当前支持模板生成的聚合方式。
# 用白名单而不是黑名单：未知类型宁可报错，也不要静默回退成模型自由发挥。
SUPPORTED_TYPES = ("sum", "avg", "count", "count_distinct")


def _check_structured_definition(
    metrics: list[MetricConfig], column_map: dict[str, ColumnInfo]
) -> list[str]:
    """d) 结构化口径的完整性校验

    type / expr 必须同时出现：只写 type 没写 expr 拼不出聚合表达式，
    只写 expr 没写 type 不知道用什么聚合函数。两种都是配置写了一半。
    filters 单独可选。

    expr 必须是字段 id 且存在于字段库，否则模板生成的 SQL 会引用不存在的列。
    """
    problems: list[str] = []

    for metric in metrics:
        has_type = bool(metric.type)
        has_expr = bool(metric.expr)

        if has_type != has_expr:
            missing = "expr" if has_type else "type"
            problems.append(
                f"指标 {metric.name}：结构化口径缺少 {missing}。"
                "type 和 expr 必须同时提供，否则无法模板生成。"
            )
            continue

        if not has_type:
            # 完全没写结构化口径，走自然语言路径，合法
            if metric.filters:
                problems.append(
                    f"指标 {metric.name}：只写了 filters 但缺少 type 和 expr，"
                    "过滤条件无法单独生效。"
                )
            continue

        if metric.type not in SUPPORTED_TYPES:
            problems.append(
                f"指标 {metric.name}：不支持的 type 「{metric.type}」，"
                f"当前支持 {list(SUPPORTED_TYPES)}。"
            )

        if metric.expr not in column_map:
            problems.append(
                f"指标 {metric.name}：expr「{metric.expr}」不是有效字段 id。"
                "请填写表名.字段名，并确认该字段已声明。"
            )
        elif metric.expr not in metric.relevant_columns:
            # reconcile_metric_columns 靠 relevant_columns 把字段补回上下文。
            # expr 不在里面时，模板生成的 SQL 会引用一个上下文里没有的字段。
            problems.append(
                f"指标 {metric.name}：expr「{metric.expr}」不在 relevant_columns 中。"
                "结构化口径的字段必须同时出现在依赖字段里，否则生成前不会被补回上下文。"
            )

    return problems


def field_text(column_info: ColumnInfo) -> str:
    """把字段的可读信息拼成一段文本用于关键词匹配

    必须拼 name + description + alias 三处：
    只匹配 name 会漏掉 order_amount 这类英文命名字段，
    「金额」只出现在 description 和 alias 里。
    """
    return (
        f"{column_info.name} {column_info.description} "
        f"{' '.join(column_info.alias or [])}"
    )


def _check_columns_exist(
    metrics: list[MetricConfig], column_map: dict[str, ColumnInfo]
) -> list[str]:
    """a) relevant_columns 里每个 id 都必须在字段库中存在"""
    problems: list[str] = []
    for metric in metrics:
        missing = [cid for cid in metric.relevant_columns if cid not in column_map]
        if missing:
            problems.append(
                f"指标 {metric.name}：依赖字段不存在 {missing}。"
                "请检查字段名拼写，或确认该字段是否已从 meta_config 中移除。"
            )
    return problems


def _check_semantic_match(
    metrics: list[MetricConfig], column_map: dict[str, ColumnInfo]
) -> list[str]:
    """b) 描述里的语义关键词要和依赖字段对得上

    只能拦住「金额配数量」这类明显矛盾，拦不住「销售额配利润字段」这种语义相近的错误。
    规则命中的场景允许用 semantic_exempt_reason 豁免，但必须写原因。
    """
    problems: list[str] = []

    for metric in metrics:
        reason = metric.semantic_exempt_reason

        # 三种状态严格区分，不能只做真值判断：
        # 空串在真值判断里和 None 一样是假值，会导致「开了开关却没写理由」被静默放过。
        if reason is not None:
            if not reason.strip():
                problems.append(
                    f"指标 {metric.name}：semantic_exempt_reason 不能为空白。"
                    "豁免语义校验时必须写明具体原因。"
                )
            # 合法豁免或空白豁免都跳过后续语义检查：
            # 空白的情况已经报错，不必再叠加一条语义不匹配的错误。
            continue

        desc = metric.description or ""
        wants_amount = any(keyword in desc for keyword in AMOUNT_KEYWORDS)
        wants_quantity = any(keyword in desc for keyword in QUANTITY_KEYWORDS)
        if not wants_amount and not wants_quantity:
            # 规则不适用（比如「复购率」「转化率」），跳过
            continue

        fields = [
            column_map[cid]
            for cid in metric.relevant_columns
            if cid in column_map  # a) 已经报过不存在的字段，这里不重复
        ]
        # 字段全都查不到时，a) 已经报过「依赖字段不存在」，
        # 这里再报一条语义不匹配只会增加噪声，跳过。
        if not fields:
            continue
        texts = [field_text(field) for field in fields]

        if wants_amount and not any("金额" in text for text in texts):
            problems.append(
                f"指标 {metric.name}：描述含金额语义，"
                f"但依赖字段 {metric.relevant_columns} 都不含金额。"
                "如需豁免请在配置里写明 semantic_exempt_reason。"
            )
        if wants_quantity and not any("数量" in text for text in texts):
            problems.append(
                f"指标 {metric.name}：描述含数量语义，"
                f"但依赖字段 {metric.relevant_columns} 都不含数量。"
                "如需豁免请在配置里写明 semantic_exempt_reason。"
            )

    return problems


def _check_alias_conflict(
    metrics: list[MetricConfig], column_map: dict[str, ColumnInfo]
) -> list[str]:
    """c) 别名冲突检测

    两类冲突都会导致同一句话同时命中多个对象，filter 阶段无从判断该保留谁：
    - 指标别名之间重叠：recall_metric 同时召回两个指标
    - 指标别名与字段别名重叠：字段召回和指标召回同时命中，语义指向不同对象
    """
    problems: list[str] = []

    # 指标别名 -> 拥有该别名的指标列表
    metric_alias_owners: dict[str, list[str]] = {}
    for metric in metrics:
        for alias in metric.alias or []:
            metric_alias_owners.setdefault(alias, []).append(metric.name)

    for alias, owners in metric_alias_owners.items():
        if len(owners) > 1:
            problems.append(
                f"别名「{alias}」被多个指标共用：{owners}。"
                "召回阶段会同时命中这些指标，过滤阶段无法区分。"
            )

    # 字段别名 -> 拥有该别名的字段列表
    field_alias_owners: dict[str, list[str]] = {}
    for column_id, column_info in column_map.items():
        for alias in column_info.alias or []:
            field_alias_owners.setdefault(alias, []).append(column_id)

    # 指标别名和字段别名重叠
    overlapping = set(metric_alias_owners) & set(field_alias_owners)
    for alias in sorted(overlapping):
        problems.append(
            f"指标别名「{alias}」（{metric_alias_owners[alias]}）"
            f"与字段 {field_alias_owners[alias]} 的别名重复。"
            "同一句话会同时命中字段召回和指标召回。"
        )

    return problems


def validate_metrics(
    metrics: list[MetricConfig], column_infos: list[ColumnInfo]
) -> None:
    """校验指标配置，有问题一次性抛出全部错误

    参数 column_infos 必须是「本次配置声明的字段 + 库里已有的字段」的合集。
    只更新指标、不声明 tables 时，由调用方从 MySQL 取现有字段传进来，
    否则 a) 会在空字段集上把所有 relevant_columns 都判为不存在。
    """
    if not metrics:
        return

    column_map = {column_info.id: column_info for column_info in column_infos}

    problems: list[str] = []
    problems.extend(_check_columns_exist(metrics, column_map))
    problems.extend(_check_semantic_match(metrics, column_map))
    problems.extend(_check_alias_conflict(metrics, column_map))
    problems.extend(_check_structured_definition(metrics, column_map))

    if problems:
        raise ValueError(
            "指标配置校验失败，构建已终止：\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )
