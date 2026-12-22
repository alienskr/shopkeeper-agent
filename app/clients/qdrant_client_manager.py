"""
Qdrant 客户端管理器

统一创建和管理 Qdrant 异步客户端
主要用于保存字段和指标的向量索引，支撑后续问数流程中的语义召回

Qdrant 客户端本身没有重试参数，网络抖动一次整个召回节点就会降级。
这里用和 RetryingEndpointEmbeddings 相同的思路，在客户端外面包一层重试：
- 只重试传输层错误和服务端临时错误（429/500/502/503/504）
- 4xx 不重试：维度不一致、过滤条件写错，重试不会变好，只会掩盖根因
- 预算：单次超时 1 秒 × 3 次 + 退避 1.5 秒，最坏 4.5 秒。
  三路召回并行，merge 节点等最慢的一路，不能照搬 Embedding 的 62 秒
"""

import asyncio
import random
from typing import cast

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from app.conf.app_config import QdrantConfig, app_config
from app.core.circuit_breaker import qdrant_breaker
from app.core.log import logger

# 服务端临时错误，值得重试
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# 首次请求 + 两次重试
MAX_ATTEMPTS = 3
# 退避基数，实际等待 0.5s、1.0s
RETRY_BASE_DELAY = 0.5


def _is_retryable(exc: Exception) -> bool:
    """只有临时性故障才重试，参数和内容层面的错误直接抛出"""
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code in RETRYABLE_STATUS
    return isinstance(
        exc,
        (
            httpx.TransportError,
            ResponseHandlingException,
            TimeoutError,
            ConnectionError,
        ),
    )


async def _with_retry(name: str, fn, *args, **kwargs):
    """按退避策略重试一个 Qdrant 调用，并在调用前后更新熔断器状态

    熔断打开时直接抛 CircuitOpenError，不发起任何连接：Qdrant 挂掉后，
    每个请求都卡在超时上等于给挂掉的服务持续加压，也会占满连接和协程资源。
    """
    qdrant_breaker.guard()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = await fn(*args, **kwargs)
        except Exception as exc:
            if attempt >= MAX_ATTEMPTS or not _is_retryable(exc):
                if _is_retryable(exc):
                    qdrant_breaker.record_failure()
                else:
                    # 4xx 说明服务可达，问题在请求本身，不应计入依赖健康度。
                    # 否则 half-open 的试探请求遇到 400 会永远卡在熔断状态
                    qdrant_breaker.record_success()
                raise
            delay = RETRY_BASE_DELAY * 2 ** (attempt - 1)
            logger.warning(
                f"Qdrant {name} 调用失败（{type(exc).__name__}），"
                f"{delay:.1f}s 后重试 {attempt}/{MAX_ATTEMPTS - 1}"
            )
            await asyncio.sleep(delay)
        else:
            qdrant_breaker.record_success()
            return result


class RetryingQdrantClient:
    """给 AsyncQdrantClient 的每个异步方法套上重试

    不逐个方法手写包装：仓储层用到的 retrieve / scroll / count / upsert /
    delete / query_points / query_batch_points / get_collection 等都要重试，
    漏一个就是一个洞。这里按属性访问统一包装，close 除外——关闭阶段再重连没有意义。
    """

    def __init__(self, client: AsyncQdrantClient):
        self._client = client

    async def close(self):
        await self._client.close()

    def __getattr__(self, name: str):
        attr = getattr(self._client, name)
        if not callable(attr) or name.startswith("_"):
            return attr

        async def call_with_retry(*args, **kwargs):
            return await _with_retry(name, attr, *args, **kwargs)

        return call_with_retry


class QdrantClientManager:
    """管理 Qdrant 客户端的初始化与关闭"""

    def __init__(self, qdrant_config: QdrantConfig):
        # 保存配置对象，后面初始化客户端时要从这里读取 host 和 port
        self.qdrant_config = qdrant_config
        # 真正创建放到 init() 里；对外 property 保证调用方拿到的是非空客户端
        self._client: AsyncQdrantClient | None = None

    @property
    def client(self) -> AsyncQdrantClient:
        """返回已初始化的客户端，未初始化时给出明确错误

        返回值类型按底层 AsyncQdrantClient 暴露：RetryingQdrantClient 通过
        ``__getattr__`` 代理全部异步方法，对调用方来说接口一致，只是多了重试。
        """
        if self._client is None:
            raise RuntimeError("Qdrant 客户端尚未初始化，请先调用 init()")
        return self._client

    def _get_url(self) -> str:
        """拼接 Qdrant 服务地址"""
        return f"http://{self.qdrant_config.host}:{self.qdrant_config.port}"

    def init(self) -> None:
        """
        显式初始化 Qdrant 客户端
        这里不在 __init__ 中直接初始化，是为了和项目的生命周期管理保持一致
        """
        raw_client = AsyncQdrantClient(
            url=self._get_url(),
            # qdrant 的类型标注写的是 int，运行时接 float；配置按秒写更直观
            timeout=self.qdrant_config.timeout,  # type: ignore[arg-type]
        )
        self._client = cast(AsyncQdrantClient, RetryingQdrantClient(raw_client))

    async def close(self) -> None:
        """关闭 Qdrant 客户端连接；未初始化时什么也不做"""
        if self._client is not None:
            await self._client.close()


# 创建一个全局的管理器对象
# 后续项目中的其他模块都通过它来获取同一套 Qdrant 客户端
qdrant_client_manager = QdrantClientManager(app_config.qdrant)


if __name__ == "__main__":
    # 先初始化客户端，后面的测试逻辑才能真正访问 Qdrant
    qdrant_client_manager.init()

    async def test():
        """执行一次集合创建、写入和查询，验证 Qdrant 接入链路"""
        client = qdrant_client_manager.client
        # 如果集合不存在，就先创建一个集合
        if not await client.collection_exists("my_collection"):
            await client.create_collection(
                collection_name="my_collection",
                vectors_config=models.VectorParams(
                    # 当前集合中的向量维度是 10
                    size=10,
                    # 使用余弦相似度作为距离计算方式
                    distance=models.Distance.COSINE,
                ),
            )

        # 向集合中写入 100 个随机 point
        # 每个 point 都有一个 id 和一个 10 维向量
        await client.upsert(
            collection_name="my_collection",
            points=[
                models.PointStruct(
                    id=i,
                    vector=[random.random() for _ in range(10)],
                )
                for i in range(100)
            ],
        )

        # 用一个随机生成的查询向量做相似度检索
        # limit=10 表示最多返回 10 条
        # score_threshold=0.8 表示只保留分数不低于 0.8 的结果
        res = await client.query_points(
            collection_name="my_collection",
            query=[random.random() for _ in range(10)],
            limit=10,
            score_threshold=0.8,
        )

        print(res)

    asyncio.run(test())
