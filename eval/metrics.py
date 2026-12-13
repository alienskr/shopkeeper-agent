"""评测指标计算

纯函数，不读库、不调模型，方便单测和复用。
样本金标结构见 eval/questions.yaml。
"""

# MySQL 的 SUM(int_col) 返回 Decimal，不是 int/float。
# 不把 Decimal 认成数值，它就会退化成字符串比对，
# "622" 和 "622.0" 这种差异会被判成不一致。
import numbers
from typing import Any

# 数值比较的相对误差。float 列在不同 SQL 写法下会有末位差异，
# 但真实算错口径时差距远大于这个量级。
REL_TOL = 1e-6


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Number) and not isinstance(value, bool)


def _value_matches(gold: Any, actual: Any) -> bool:
    """单个值是否一致

    数值走容差比较，其余走字符串比较（去掉首尾空白）。
    None 只和 None 相等：查询返回 NULL 和返回 0 是两件不同的事。

    金标写成列表时表示「任一即可」。同一个语义在 SQL 里可以有多种合法形态：
    月份可以是整数 1，也可以是 '2025-01'。强行规定一种写法，
    评测衡量的就是模型的格式偏好，不是它算得对不对。
    """
    if isinstance(gold, list):
        return any(_value_matches(candidate, actual) for candidate in gold)
    if gold is None or actual is None:
        return gold is None and actual is None
    if _is_number(gold) and _is_number(actual):
        # Decimal 和 float 直接相减会抛 TypeError，统一转成 float 再比。
        # 金额量级下 float 的精度足够，这里只判断「是否同一个数」。
        gold_number = float(gold)
        actual_number = float(actual)
        if gold_number == 0:
            return abs(actual_number) < 1e-9
        return abs(actual_number - gold_number) / abs(gold_number) <= REL_TOL
    return str(gold).strip() == str(actual).strip()


def _row_matches(gold_row: dict, actual_row: dict) -> bool:
    """一行数据是否一致

    列名不参与比对：sum(order_amount) 和 sum(o.order_amount) 是同一个结果，
    模型给的别名也不同。只比值，按顺序一一对应。
    """
    gold_values = list(gold_row.values())
    actual_values = list(actual_row.values())
    if len(gold_values) != len(actual_values):
        return False
    return all(
        _value_matches(gold_value, actual_value)
        for gold_value, actual_value in zip(gold_values, actual_values)
    )


def result_matches(gold: list[dict] | None, actual: list[dict] | None) -> bool:
    """结果集是否一致

    行序不参与比对：GROUP BY 结果的顺序取决于数据本身的排序，
    同一意图写出 ORDER BY 与否都算正确。用贪心匹配把每一行金标
    配到一行实际结果上，匹配不上就判错。
    """
    gold_rows = gold or []
    actual_rows = actual or []
    if len(gold_rows) != len(actual_rows):
        return False
    if not gold_rows:
        return True

    unused = list(actual_rows)
    for gold_row in gold_rows:
        matched_index = next(
            (
                index
                for index, actual_row in enumerate(unused)
                if _row_matches(gold_row, actual_row)
            ),
            None,
        )
        if matched_index is None:
            return False
        unused.pop(matched_index)
    return True


def recall_rate(gold_ids: list[str], actual_ids: list[str]) -> float | None:
    """召回率：金标里有多少被捞到了

    金标为空时返回 None，不参与聚合。负样本没有金标字段，
    把它算成 0 或 1 都会失真。
    """
    if not gold_ids:
        return None
    gold_set = set(gold_ids)
    return len(gold_set & set(actual_ids)) / len(gold_set)


def precision_rate(gold_ids: list[str], actual_ids: list[str]) -> float | None:
    """精度：捞到的东西里有多少是金标

    这个数不追求高。召回阶段宁多勿少，精度低说明 filter 负担重，
    但漏召回是上限问题，噪声只是成本问题。
    """
    if not actual_ids:
        return None
    gold_set = set(gold_ids)
    return len(gold_set & set(actual_ids)) / len(set(actual_ids))


def average(values: list[float | None]) -> float | None:
    """忽略 None 求平均"""
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)
