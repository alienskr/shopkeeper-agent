"""SQL 结构断言

第 43 项的要求是「必须出现 sum(fact_order.order_amount)」这类结构断言，
和「结果对不对」是两件事。

为什么两个都要：

- 只看结果：模型可能算出对的数字但换了字段或过滤逻辑，换个时间范围就错。
  比如 AOV 用 SUM 代替 AVG，某个切片的数据碰巧接近，结果比对会通过。
- 只看结构：SQL 里有 `AVG(order_amount)` 但 WHERE 写错，结构断言照样通过。

结构断言的粒度是「片段」，不是完整 SQL 树。上 AST 需要引依赖，
而且要处理别名、括号、函数嵌套，收益不抵成本。正则片段能覆盖
「必须用某个字段」「必须用某个聚合」「必须有某个条件」这三类，
正是第 39 项那类配置错误的表现形式。

匹配前先做两件事：
1. 去掉 SQL 注释 —— 模型有时会写 `-- 按订单金额求和\nSUM(order_amount)`，
   注释里出现的字段名不该算数
2. 去掉反引号并压缩空白 —— 模型生成的 SQL 经常带反引号
   （``SUM(`o`.`order_amount`)``）和任意换行。反引号只是标识符引用，
   不影响语义，统一去掉能让正则简单一半。

归一化之后的正则里用 `\\s*` 而不是 `\\s+`，允许函数名和括号之间有空格。
"""

import re


def normalize_sql(sql: str) -> str:
    """去掉注释和反引号、压缩空白，让正则匹配不受排版影响

    不转大小写：正则里自己用 re.IGNORECASE。
    这里改了大小写，反而没法在需要区分字面量时保持原样。
    """
    if not sql:
        return ""

    # 去掉 -- 行注释和 /* */ 块注释。
    # 块注释用非贪婪匹配，避免两个块注释之间的内容被整段吃掉。
    text = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", " ", text)
    # 反引号只是标识符引用语法，去掉后不影响字段名和函数名的匹配
    text = text.replace("`", "")
    # 压缩所有空白（含换行）成单空格
    text = re.sub(r"\s+", " ", text).strip()
    return text


def check_patterns(sql: str, patterns: list[str] | None) -> list[str]:
    """检查必须出现的片段，返回没匹配上的那些

    返回空列表表示全部命中。没配 patterns 时返回空列表（不适用），
    不返回 None —— 调用方不用区分「没配」和「全过了」，
    报告里用 `metric` 字段判断这条样本是否要求结构断言。
    """
    if not patterns:
        return []

    text = normalize_sql(sql)
    return [
        pattern
        for pattern in patterns
        if not re.search(pattern, text, flags=re.IGNORECASE)
    ]


def check_forbidden(sql: str, patterns: list[str] | None) -> list[str]:
    """检查禁止出现的片段，返回命中的那些

    典型用途：AOV 的 SQL 里不该出现 SUM(order_quantity)。
    正则匹配到就说明模型用错了字段。
    """
    if not patterns:
        return []

    text = normalize_sql(sql)
    return [
        pattern for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE)
    ]


def judge_structure(
    sql: str,
    gold_patterns: list[str] | None,
    forbidden_patterns: list[str] | None,
) -> dict:
    """综合判定结构是否正确

    返回结构化的结果，让报告能区分「缺了该有的」和「多了不该有的」。
    """
    missing = check_patterns(sql, gold_patterns)
    violated = check_forbidden(sql, forbidden_patterns)
    return {
        "structure_passed": not missing and not violated,
        "missing_patterns": missing,
        "violated_patterns": violated,
    }
