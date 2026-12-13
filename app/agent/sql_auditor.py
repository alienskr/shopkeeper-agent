"""
SQL 安全审计

在 EXPLAIN 之前拦掉不该执行的语句。EXPLAIN 只能判断「数据库能不能解析」，
拦不住写操作 —— MySQL 5.6+ 的 EXPLAIN 支持 INSERT / UPDATE / DELETE / REPLACE，
所以 `explain delete from fact_order` 会通过校验，随后 run_sql 真的删数据。

这一层是提示词的补充，不是替代：
- generate_sql / correct_sql 的提示词已经禁止写操作，但提示词是软约束
- 第 55 项的数据库账号最小权限是硬边界，这里属于「代码层的第二道防线」

只做确定性的语法层检查，不试图理解业务语义。
"""

import re

# 只允许以 SELECT / WITH 开头的查询。WITH 用于 CTE，最终仍然是查询。
_ALLOWED_PREFIX = re.compile(r"^\s*(?:select|with)\b", re.IGNORECASE)

# 写操作和 DDL 关键字。按词边界匹配，避免 select * from order_created 这类表名误伤。
_DANGEROUS_ACTIONS = re.compile(
    r"\b(?:insert|update|delete|drop|truncate|alter|create|replace|rename|grant|revoke)\b",
    re.IGNORECASE,
)

# 会留下副作用的函数：读写文件、执行系统命令、写入 OUTFILE
_DANGEROUS_FUNCTIONS = re.compile(
    r"\b(?:load_file|into\s+outfile|into\s+dumpfile)\b", re.IGNORECASE
)


class UnsafeSQLError(ValueError):
    """SQL 未通过安全审计"""


def audit_sql(sql: str) -> str:
    """检查 SQL 是否只读且无明显危险写法，不合法时抛 UnsafeSQLError

    返回原 SQL 方便链式调用。检查本身不改写语句。
    """
    text = (sql or "").strip()
    if not text:
        raise UnsafeSQLError("SQL 为空")

    # 去掉注释后再检查，避免 /* delete */ select 这类写法绕过前缀判断
    stripped = _strip_comments(text)

    if not _ALLOWED_PREFIX.match(stripped):
        raise UnsafeSQLError(
            "只允许执行查询语句（SELECT / WITH），拒绝执行："
            f"{stripped[:40]}"
        )

    # 关键字检查用原文而不是去注释后的文本。
    # 注释里出现写操作关键字本身就可疑：正常查询没有理由写 /* delete */，
    # 而 model 生成这种内容往往意味着它在试探。宁可误杀，不可放过。
    matched = _DANGEROUS_ACTIONS.search(text)
    if matched:
        raise UnsafeSQLError(
            f"SQL 中不允许出现写操作或 DDL 关键字：{matched.group(0)}"
        )

    matched = _DANGEROUS_FUNCTIONS.search(text)
    if matched:
        raise UnsafeSQLError(f"SQL 中不允许出现危险函数：{matched.group(0)}")

    return sql


def _strip_comments(sql: str) -> str:
    """去掉 SQL 注释，防止用注释包住关键字绕过检查"""
    # 块注释 /* ... */
    text = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    # 行注释 -- ... 和 # ...
    text = re.sub(r"(?:--|#)[^\n]*", " ", text)
    return text.strip()
