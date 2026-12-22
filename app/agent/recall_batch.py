"""召回节点的批量 Embedding 工具

第 18 项：字段、指标和表级路由召回都需要把一组关键词转成查询向量。
逐关键词调用 aembed_query 会串行发起多次 HTTP 请求，统一改成按批调用
aembed_documents，降低召回阶段延迟。批次大小和构建服务保持一致。
"""

from langchain_huggingface import HuggingFaceEndpointEmbeddings

from app.core.deadline import Deadline
from app.core.log import logger

# 单次批量向量化的文本条数上限，和元数据构建服务保持一致
EMBEDDING_BATCH_SIZE = 20


async def embed_keywords(
    embedding_client: HuggingFaceEndpointEmbeddings,
    keywords: list[str],
    deadline: Deadline,
) -> list[tuple[str, list[float]]]:
    """批量向量化关键词，返回按输入顺序排列的 (关键词, 向量) 列表

    deadline 剩余时间不足时停止后续批次，已生成的向量保留，调用方继续
    使用已有结果做检索。
    """
    results: list[tuple[str, list[float]]] = []
    for start in range(0, len(keywords), EMBEDDING_BATCH_SIZE):
        if deadline.remaining() <= 0.2:
            logger.warning("召回阶段预算不足，提前结束 Embedding")
            break
        batch = keywords[start : start + EMBEDDING_BATCH_SIZE]
        embeddings = await embedding_client.aembed_documents(batch)
        results.extend(zip(batch, embeddings, strict=True))
    return results
