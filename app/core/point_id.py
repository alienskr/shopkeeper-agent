"""
确定性 point id 生成

同一个实体的同一类语义文本永远算出同一个 Qdrant point id，
这样重跑构建脚本时 upsert 是覆盖写而不是不断追加新点。

id 由三部分确定：实体 id + 语义类型 + 原始文本。
原始文本进了 id，所以文本一改，id 就变；旧点不会被覆盖，
要清掉它属于删除检测的职责。
"""

import uuid

# 固定命名空间，写死在代码里。一旦对外使用就不能再改，
# 否则同一份配置会算出一套全新的 id，产生两倍的数据。
POINT_ID_NAMESPACE = uuid.UUID("3d1f8a2e-5c47-4b90-9e61-2a7f0c8d4b13")

# 一个实体拆成哪几类语义入口
KIND_NAME = "name"
KIND_DESC = "desc"
KIND_ALIAS = "alias"
KIND_DOMAIN = "domain"


def build_point_id(entity_id: str, kind: str, text: str) -> str:
    """根据实体 id 语义类型 原始文本算出稳定的 point id

    同一个实体下 alias 重复时算出的 id 会相同，重复别名自然被去重。
    """
    return str(uuid.uuid5(POINT_ID_NAMESPACE, f"{entity_id}::{kind}::{text}"))
