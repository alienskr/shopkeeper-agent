"""
SQL 结果合理性校验

承担两类保护，都在 run_sql 执行前后生效：

1. 执行前：给没有 limit 的查询补一个兜底 limit，防止聚合类查询被误写成全表返回
2. 执行后：检查结果是否为空、行数是否异常、数值是否量级离谱

这里只做「明显不合理」的判定，不做业务正确性判断。
判定过的结果交给模型或用户，判定不过的写成一条可读的提示，避免返回空表或明显错误数字。
"""

import re

# 兜底 limit。问数场景一次返回十万行没有意义，只会拖垮前端。
DEFAULT_LIMIT = 1000

# 数值量级异常判定用的绝对阈值。数仓里金额类的合理上界远低于这个数，
# 超过它基本可以确定是聚合层级错了（比如漏了 group by 导致全表求和）。
MAX_REASONABLE_NUMBER = 1e13


def ensure_limit(sql: str) -> str:
    """给没有 limit 的 SQL 补一个兜底 limit

    已经有 limit 的不动：用户或模型显式指定的行数应该被尊重。
    聚合查询（不带 group by 的 sum/count 等）本来就只返回一行，补不补都一样，
    统一补上是为了让「忘记写 limit」这件事不会变成全表返回。

    检测要求 limit 前面是空白或语句开头、后面紧跟数字或占位符，
    这样 where name = 'limit_test' 这种落在字符串里的词不会被误判。
    """
    if re.search(r"(?:^|\s)limit\s+[\d?%:]", sql, flags=re.IGNORECASE):
        return sql
    return f"{sql.rstrip().rstrip(';')}\nLIMIT {DEFAULT_LIMIT}"


def check_result(rows: list[dict]) -> str | None:
    """检查结果是否明显不合理，返回提示文本；没问题返回 None

    只覆盖三类信号：
    - 空结果：多半是过滤条件写错或取值不匹配，应该回问而不是直接返回空表
    - 数值量级离谱：聚合层级错误的典型症状
    - 单行单列出现 None：聚合字段全空，说明字段选错了
    """
    if not rows:
        return "查询没有返回任何数据。可能是过滤条件中的取值与实际数据不匹配，请确认后重问。"

    if len(rows) == 1 and len(rows[0]) == 1:
        value = next(iter(rows[0].values()))
        if value is None:
            return "查询结果为空值，可能是聚合字段选择有误，请确认指标口径后重问。"

    for row in rows:
        for column, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if abs(value) >= MAX_REASONABLE_NUMBER:
                    return (
                        f"查询结果中 {column} 的量级异常（{value}），"
                        "可能是聚合层级或字段选择有误，请核对后重问。"
                    )
    return None
