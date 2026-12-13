"""
模型输出名称归一化

filter 节点让模型只返回「保留哪些表 / 字段 / 指标」的名字，程序按名字去原结构里挑。
模型输出和原始结构做严格字符串比较时，以下无害偏差会导致静默丢失：

- 前后空格
- 大小写不一致（OrderID vs order_id）
- 表名带反引号或库名前缀（`dw`.`fact_order`）
- 全角字符

这里的做法是把两侧都归一化后比较，同时把「模型输出了但没匹配上」的名字记下来。
这条日志是排查召回和过滤质量的关键数据，否则字段被静默丢掉时无从追查。
"""


# 全角字符转半角，覆盖常见的中文标点和全角 ASCII 区间
_FULLWIDTH_OFFSET = 0xFEE0


def normalize_name(name: str) -> str:
    """把模型输出的名字归一化成可以和原始结构比较的形式

    只处理确定无害的差异，不做模糊匹配：
    - 去掉反引号和库名前缀，只保留最后一段表名
    - 全角转半角
    - 去空格、转小写
    """
    text = str(name).strip()

    # 去掉 MySQL 标识符的反引号，以及 db.table 形式里的库名前缀
    text = text.replace("`", "")
    if "." in text:
        text = text.rsplit(".", 1)[-1]

    # 全角转半角：全角 ASCII 区间整体偏移回半角
    text = "".join(
        chr(ord(ch) - _FULLWIDTH_OFFSET)
        if 0xFF01 <= ord(ch) <= 0xFF5E
        else ch
        for ch in text
    )
    return text.strip().lower()


def normalize_json_keys(payload: dict) -> dict:
    """把模型返回的「表名 -> 字段列表」结构的键统一归一化

    归一化后如果撞名，后面的覆盖前面的。撞名本身说明模型输出有歧义，
    这里交给调用方通过日志发现，不做额外处理。
    """
    normalized: dict[str, list[str]] = {}
    for raw_table, columns in payload.items():
        if not isinstance(columns, list):
            continue
        normalized[normalize_name(raw_table)] = [
            normalize_name(column) for column in columns if str(column).strip()
        ]
    return normalized


def normalize_json_list(payload: list) -> list[str]:
    """把模型返回的名字数组统一归一化"""
    return [normalize_name(item) for item in payload if str(item).strip()]


def unmatched_names(returned: set[str], matched: set[str]) -> set[str]:
    """算出模型返回了、但没能匹配到任何原始结构的名字

    调用方拿到非空结果时应该打 warning。字段被丢弃却不留痕迹，
    是整个过滤环节最难排查的一类问题。
    """
    return returned - matched
