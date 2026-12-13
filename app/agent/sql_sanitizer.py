"""
SQL 输出清洗

模型被提示词要求只输出纯 SQL，但仍然会稳定地包一层 markdown 代码块，
或者在前面加一句「SQL：」。这类包装可以无损修复，没必要花一次 LLM 调用去重试。

调用点有三处，各负责一件事：
- generate_sql / correct_sql 的 return 前：让写进 State 的 sql 是干净的，
  日志、SSE 推送、checkpoint 里都不会带 markdown 包裹
- run_sql 执行前：最后一道闸。图结构以后改了，或者有人加了新的 SQL 产出节点，
  这里能兜住，不至于把带代码块的语句直接丢给数据库
"""

import re

# 匹配开头的 ``` 或 ```sql，以及结尾的 ```
_CODE_FENCE = re.compile(r"^\s*```(?:sql)?\s*|\s*```\s*$", re.IGNORECASE)
# 匹配模型自带的「SQL：」「查询语句：」前缀
_LEADING_LABEL = re.compile(r"^\s*(?:SQL|查询语句)\s*[:：]\s*", re.IGNORECASE)


def sanitize_sql(raw: str) -> str:
    """去掉 markdown 代码块和标签前缀，返回可以直接交给数据库的 SQL

    只做无损清理：不改写 SQL 内部内容，不补默认值。
    结尾分号一并去掉，因为部分场景下会被拼进 limit 后缀，留着会变成语法错误。
    """
    if not raw:
        return ""

    text = _CODE_FENCE.sub("", raw)
    text = _LEADING_LABEL.sub("", text)
    return text.strip().rstrip(";").strip()
