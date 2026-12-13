"""
Qdrant point payload 的构建元数据

point id 由 实体 id + 语义类型 + 原始文本 算出，payload 里再存一份语义类型、
内容哈希和产出向量的模型短名，用于三件事：
1. 重跑构建时判断某个点是否需要重新调用 Embedding
2. 从库里反查一个点是怎么算出来的
3. 换 Embedding 模型后识别哪些点是旧模型算的

这三个字段以下划线开头，且不属于任何业务实体，读取 payload 反序列化成实体前
必须先用 strip_payload_meta 过滤掉，否则 ColumnInfo(**payload) 会报未知参数。
"""

import hashlib
from typing import Any

# 该点对应的语义入口类型：name / desc / alias
PAYLOAD_KIND = "_kind"
# embedding_text 的 sha256，文本没变就复用旧向量
PAYLOAD_CONTENT_HASH = "_content_hash"
# 产出该向量的模型短名。集合名已经带模型标识，这里再记一份用于校验集合内容
PAYLOAD_EMBEDDING_MODEL = "_embedding_model"

PAYLOAD_META_KEYS = frozenset(
    {PAYLOAD_KIND, PAYLOAD_CONTENT_HASH, PAYLOAD_EMBEDDING_MODEL}
)


def content_hash(text: str) -> str:
    """对参与向量化的原始文本算哈希，文本一变哈希就变"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_payload(
    entity_payload: dict, kind: str, text: str, embedding_model: str
) -> dict:
    """在实体 payload 之上附加构建元数据

    embedding_model 必填：缺了这个字段就失去了判断「点是哪个模型算的」
    的依据，而它正是第 17 项要防的东西。不给默认值，避免调用方漏传。
    """
    return {
        **entity_payload,
        PAYLOAD_KIND: kind,
        PAYLOAD_CONTENT_HASH: content_hash(text),
        PAYLOAD_EMBEDDING_MODEL: embedding_model,
    }


def strip_payload_meta(payload: dict[str, Any] | None) -> dict[str, Any]:
    """去掉构建元数据，还原成可以直接构造业务实体的字典

    Qdrant 的 point.payload 允许为空（写入时没带 payload 或按 id 读取时）。
    这种情况返回空字典，让上层按统一路径处理；构造实体时会因缺少必填
    字段明确报错，而不是在这里因为 ``None.items()`` 抛 AttributeError。
    """
    return {
        key: value
        for key, value in (payload or {}).items()
        if key not in PAYLOAD_META_KEYS
    }
