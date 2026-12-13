"""
指标 SQL 模板

指标口径有两类来源：
- 自然语言：description 写清楚，由模型理解后自由生成聚合表达式
- 结构化：type / expr / filters 齐备，程序能直接算出聚合表达式

模型对 description 的理解每次都可能不一样，同一个问题两次算出不同的结果。
结构化指标把「聚合表达式」这部分从模型手里拿走，只留下分组、时间范围这类
必须由用户问题决定的部分。

为什么不做成完整 SQL：
决定最终 SQL 的还有 GROUP BY、时间范围、排序，这些都要读用户问题。
模板只负责聚合表达式和固定过滤条件，模型负责其余部分。

为什么生成表达式而不是校验模型输出：
校验只能发现错，发现之后还得让模型重来一遍。直接给出正确表达式，
模型只有「照抄」和「不照抄」两种可能，后者概率低得多。

这里只覆盖 sum / avg / count / count_distinct。
比率、时间窗口、派生指标需要嵌套结构（分子分母、窗口字段），
在真正出现这类指标之前不引入，避免 DSL 先长成没人用的复杂度。
"""

from app.agent.state import MetricInfoState
from app.core.log import logger

# 聚合方式到 SQL 函数的映射。集合与 metric_validator.SUPPORTED_TYPES 保持一致，
# 那边负责在构建期拒绝不支持的取值，这里是运行期的第二道门。
AGGREGATE_FUNCTIONS = {
    "sum": "SUM",
    "avg": "AVG",
    "count": "COUNT",
    "count_distinct": "COUNT(DISTINCT ",
}


def build_metric_expr(metric_info: MetricInfoState) -> str | None:
    """按结构化口径生成聚合表达式

    返回 None 表示这个指标没有完整结构化口径，走自然语言路径。

    expr 是「表名.字段名」的字段 id，这里只取字段名部分：
    表名单独给出，让模型自己决定用真实表名还是别名。
    直接拼 `表名`.`字段名` 会和模型给的表别名冲突（FROM fact_order t 之后
    `fact_order`.`order_amount` 就失效了）。
    """
    metric_type = metric_info.get("type")
    expr = metric_info.get("expr")
    if not metric_type or not expr:
        return None

    function = AGGREGATE_FUNCTIONS.get(metric_type)
    if function is None:
        # 构建期校验应该已经拦住。走到这里说明库里的配置是旧数据，
        # 或者有人绕过构建直接改了元数据库。降级到自然语言路径。
        logger.warning(
            f"指标 {metric_info.get('name')} 的 type「{metric_type}」不被模板支持，改走自然语言路径"
        )
        return None

    column_name = expr.split(".", 1)[1] if "." in expr else expr
    if metric_type == "count_distinct":
        return f"COUNT(DISTINCT {column_name})"
    return f"{function}({column_name})"


def build_metric_hints(
    metric_infos: list[MetricInfoState],
) -> tuple[list[dict], int, int]:
    """把指标上下文整理成提示词要用的结构

    返回值：(给提示词的指标列表, 结构化指标数, 自然语言指标数)

    覆盖率数字要记日志：它决定以后要不要继续扩 DSL。
    如果线上绝大多数问题都落在自然语言指标上，继续加结构化字段的收益就很低。
    """
    structured_count = 0
    hints: list[dict] = []

    for metric_info in metric_infos:
        hint = dict(metric_info)
        expr = build_metric_expr(metric_info)

        # type / expr / filters 是给程序看的中间形态，模型看到的是算好的表达式。
        # 把中间形态留在提示词里只会让模型再猜一遍 AGGREGATE_FUNCTIONS 的含义。
        # filters 先从 TypedDict 取出再删，避免从 dict[str, object] 里 pop 后丢类型
        filters = metric_info.get("filters")
        hint.pop("type", None)
        hint.pop("expr", None)
        hint.pop("filters", None)

        if expr is None:
            # 自然语言路径：不额外加字段，保持和改造前完全一致的提示词形态
            hints.append(hint)
            continue

        structured_count += 1
        hint["sql_expr"] = expr
        if filters:
            hint["fixed_filters"] = list(filters)
        hints.append(hint)

    natural_count = len(metric_infos) - structured_count
    return hints, structured_count, natural_count
