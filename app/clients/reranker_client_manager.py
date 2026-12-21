"""
Reranker 客户端管理器

第 22 项：cross-encoder 重排。TEI 容器加载 bge-reranker-base，通过 /rerank
给「用户问题 + 候选字段文本」打分。

reranker 是可降级依赖：
- 它是质量增强环节，不是数据来源；不可用时直接跳过重排，沿用向量召回分数顺序
- 启动时只做一次可选探测，不在 init 里阻塞等待 warmup
- 运行期失败由调用节点捕获后回退，不中断问数链路

重试只覆盖传输错误、超时和 5xx/429。4xx 说明请求本身有问题，重试不会变好。
"""

import asyncio
from typing import Any

import httpx

from app.conf.app_config import RerankerConfig, app_config
from app.core.circuit_breaker import reranker_breaker
from app.core.log import logger

# 服务端临时错误，值得重试
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# 退避基数，实际等待 0.2s、0.4s
RETRY_BASE_DELAY = 0.2
# TEI reranker 单次请求最多 32 条文本（超过返回 413）。候选超过这个数时
# 客户端分批发，和 compose 里的 MAX_BATCH_SIZE 保持一致
RERANK_BATCH_SIZE = 32


def _is_retryable(exc: Exception) -> bool:
    """只有临时性故障才重试，请求参数错误等直接抛出"""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return isinstance(exc, (httpx.TransportError, TimeoutError))


def _parse_scores(payload: Any, count: int) -> list[tuple[int, float]]:
    """解析 TEI /rerank 返回的 [{index, score}]，过滤越界和非法条目

    返回 (候选下标, 分数) 列表，按分数降序。TEI 已经排序过，这里再排一次
    是因为解析层要保证排序语义，不依赖服务端实现细节。
    """

    if not isinstance(payload, list):
        raise ValueError(f"reranker 返回不是数组：{type(payload).__name__}")

    scores: dict[int, float] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        score = item.get("score")
        if (
            isinstance(index, int)
            and 0 <= index < count
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
        ):
            scores[index] = float(score)

    if not scores:
        raise ValueError("reranker 返回里没有合法的 index/score")

    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class RerankerClient:
    """TEI /rerank 的异步客户端，带有限重试和熔断"""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self.max_attempts = max(1, config.max_attempts)
        self._http = httpx.AsyncClient(
            base_url=f"http://{config.host}:{config.port}",
            timeout=config.timeout,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def ping(self) -> None:
        """发一次最小 rerank 请求，验证模型已经加载并可以打分"""
        await self.rerank("ready", ["ready"])

    async def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """对候选文本打分，返回按分数降序的 (下标, 分数)

        文本超过 RERANK_BATCH_SIZE 时分批请求，返回的下标映射回调用方传入的
        原始列表位置。
        """

        if not texts:
            return []

        results: list[tuple[int, float]] = []
        for offset in range(0, len(texts), RERANK_BATCH_SIZE):
            batch = texts[offset : offset + RERANK_BATCH_SIZE]
            batch_scores = await self._rerank_batch(query, batch)
            results.extend((offset + index, score) for index, score in batch_scores)
        return sorted(results, key=lambda pair: pair[1], reverse=True)

    async def _rerank_batch(
        self, query: str, texts: list[str]
    ) -> list[tuple[int, float]]:
        """请求单批文本，带有限重试和熔断"""
        reranker_breaker.guard()
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await self._http.post(
                    "/rerank",
                    json={"query": query, "texts": texts},
                )
                response.raise_for_status()
                scores = _parse_scores(response.json(), len(texts))
            except Exception as exc:
                retryable = _is_retryable(exc)
                if attempt >= self.max_attempts or not retryable:
                    if retryable:
                        reranker_breaker.record_failure()
                    else:
                        # 4xx 说明服务可达，问题在请求本身
                        reranker_breaker.record_success()
                    raise
                delay = RETRY_BASE_DELAY * 2 ** (attempt - 1)
                logger.warning(
                    f"Reranker 调用失败（{type(exc).__name__}），"
                    f"{delay:.1f}s 后重试 {attempt}/{self.max_attempts - 1}"
                )
                await asyncio.sleep(delay)
            else:
                reranker_breaker.record_success()
                return scores

        raise RuntimeError("Reranker 重试次数配置无效")


class RerankerClientManager:
    """管理 RerankerClient 的生命周期"""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._client: RerankerClient | None = None

    @property
    def client(self) -> RerankerClient:
        """返回已初始化的客户端，未初始化时给出明确错误"""
        if self._client is None:
            raise RuntimeError("Reranker 客户端尚未初始化，请先调用 init()")
        return self._client

    def init(self) -> None:
        """创建客户端。不在这里等待服务就绪，reranker 不可用时由节点回退"""
        self._client = RerankerClient(self.config)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()


# 模块级单例，供问数节点和启动探测复用
reranker_client_manager = RerankerClientManager(app_config.reranker)


if __name__ == "__main__":

    async def test():
        reranker_client_manager.init()
        try:
            pairs = await reranker_client_manager.client.rerank(
                "统计华北地区的销售总额",
                ["订单金额", "订单编号", "地区名称"],
            )
            print(pairs)
        finally:
            await reranker_client_manager.close()

    asyncio.run(test())
