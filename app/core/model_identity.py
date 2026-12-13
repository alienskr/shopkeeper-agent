"""Embedding 模型身份

向量维度、集合名和 point 上的模型标记，都以实际服务的模型为准。

配置里的 embedding.model 只是客户端标识：HuggingFaceEndpointEmbeddings
把它设给 InferenceClient，之后这个 client 又被换成指向本地 TEI 地址的实例，
模型名不出现在任何请求里。真正产出向量的是容器启动时 MODEL_ID 加载的模型。

所以模型身份有两个来源：
- 声明来源：embedding.model，构建集合名时用它，同步可得
- 事实来源：TEI /info 返回的 model_id，初始化时用它校验声明
两者不一致直接报错，避免集合名和内容对不上。
"""

import re

from app.conf.app_config import app_config

# 短名里只允许小写字母、数字和下划线
_SLUG_SPLIT = re.compile(r"[^a-z0-9]+")


def model_slug(model: str) -> str:
    """把模型标识压成集合名和 payload 可用的短名

    BAAI/bge-large-zh-v1.5 -> bge_large_zh_v1_5

    去掉组织前缀，以具体权重名为准；保留版本号，v1 和 v1.5 的向量空间
    不通用，不能共用一个集合。
    """
    name = model.rstrip("/").rsplit("/", 1)[-1].strip().lower()
    return _SLUG_SPLIT.sub("_", name).strip("_")


def current_model_slug() -> str:
    """当前配置声明的模型短名"""
    return model_slug(app_config.embedding.model)


def build_collection_name(base: str) -> str:
    """集合名带上模型短名

    换模型等于换集合：旧集合原样保留可回滚，两个模型的向量不会进同一个
    集合，从命名上杜绝混用。
    """
    return f"{base}_{current_model_slug()}"


async def probe_dimension(embedding_client) -> int:
    """探测 Embedding 模型实际输出的向量维度

    维度是模型输出的属性，不是部署参数。写进配置的数字和容器实际加载的
    模型可能不一致，而且不一致时没有任何报错路径能提前发现 —— 集合按错的
    维度建出来，要到第一次写入才炸。探一次真实输出长度，作为唯一依据。
    """
    probe = await embedding_client.aembed_query("维度探测")
    return len(probe)
