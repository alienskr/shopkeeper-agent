"""
Embedding 客户端管理器

负责按配置初始化 Embedding 服务客户端，并为字段、指标和用户问题的向量化
提供统一访问入口

TEI 容器在模型 warmup 期间虽然已经监听端口，但后端没准备好会直接拒绝请求，
huggingface_hub 会把它包装成 502 Bad Gateway。这里补上两层保护：初始化时
等待服务就绪，运行中遇到 502/503/504 或连接异常时自动退避重试
"""

import asyncio
import time
from typing import Any, Callable, ClassVar, Optional, TypeVar, cast

import httpx
from huggingface_hub import AsyncInferenceClient, InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from app.conf.app_config import EmbeddingConfig, app_config
from app.core.log import logger
from app.core.model_identity import model_slug

# 这些状态码代表服务暂时不可用，值得重试
RETRYABLE_STATUS = {502, 503, 504}

T = TypeVar("T")


class RetryingEndpointEmbeddings(HuggingFaceEndpointEmbeddings):
    """在 TEI 服务短暂不可用时自动重试的 Embedding 客户端"""

    # 最多尝试 3 次，退避 0.5s、1.0s，最坏额外等待 1.5 秒。
    # 原来的 6 次 / 62 秒是为容器冷启动设计的，但启动就绪由 init() 的
    # readiness probe 负责；运行期一次调用不该独占召回阶段的全部预算
    max_attempts: ClassVar[int] = 3
    # 首次重试等待秒数，之后按 2 的幂次递增
    retry_base_delay: ClassVar[float] = 0.5

    @classmethod
    def _should_retry(cls, exc: Exception) -> bool:
        """只有服务端暂时不可用或连接中断才重试，参数错误等直接抛出"""
        if isinstance(exc, HfHubHTTPError):
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return status in RETRYABLE_STATUS
        return isinstance(exc, (httpx.TransportError, TimeoutError))

    def _call_with_retry(self, func: Callable[..., T], *args, **kwargs) -> T:
        """同步调用的重试包装"""
        for attempt in range(1, self.max_attempts + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if attempt >= self.max_attempts or not self._should_retry(exc):
                    raise
                delay = self.retry_base_delay * 2 ** (attempt - 1)
                logger.warning(
                    f"Embedding 同步调用失败（{type(exc).__name__}），"
                    f"{delay:.0f}s 后重试 {attempt}/{self.max_attempts}"
                )
                time.sleep(delay)
        # 循环次数为正时走不到这里；max_attempts 被改成 0 时给出明确错误
        raise RuntimeError("Embedding 重试次数配置无效")

    async def _call_with_retry_async(
        self, func: Callable[..., Any], *args, **kwargs
    ) -> Any:
        """异步调用的重试包装，等待期间不阻塞事件循环"""
        for attempt in range(1, self.max_attempts + 1):
            try:
                return await func(*args, **kwargs)
            except Exception as exc:
                if attempt >= self.max_attempts or not self._should_retry(exc):
                    raise
                delay = self.retry_base_delay * 2 ** (attempt - 1)
                logger.warning(
                    f"Embedding 异步调用失败（{type(exc).__name__}），"
                    f"{delay:.0f}s 后重试 {attempt}/{self.max_attempts}"
                )
                await asyncio.sleep(delay)
        raise RuntimeError("Embedding 重试次数配置无效")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """同步批量向量化，失败时按退避策略重试"""
        return self._call_with_retry(super().embed_documents, texts)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """异步批量向量化，失败时按退避策略重试"""
        result = await self._call_with_retry_async(super().aembed_documents, texts)
        return cast(list[list[float]], result)


class EmbeddingClientManager:
    """管理 Embedding 服务客户端的初始化与复用"""

    # 就绪探测的间隔秒数。等待上限从 config.startup_timeout 读，
    # 和 docker-compose 的 healthcheck start_period 共用同一个环境变量
    probe_interval: ClassVar[float] = 2.0

    def __init__(self, config: EmbeddingConfig):
        self._client: Optional[HuggingFaceEndpointEmbeddings] = None
        self.config = config
        # 服务端实际加载的模型标识，来自 TEI /info。拿不到时为 None
        self.model_id: Optional[str] = None

    @property
    def client(self) -> HuggingFaceEndpointEmbeddings:
        """返回已初始化的客户端，未初始化时给出明确错误"""
        if self._client is None:
            raise RuntimeError("Embedding 客户端尚未初始化，请先调用 init()")
        return self._client

    def _get_url(self) -> str:
        """拼接 Embedding 服务地址"""
        return f"http://{self.config.host}:{self.config.port}"

    def _wait_until_ready(self):
        """等待 TEI 服务真正能返回向量，避免在 warmup 期间调用被拒

        等待上限来自配置的 startup_timeout，和 docker-compose 的
        healthcheck start_period 共用 EMBEDDING_STARTUP_TIMEOUT，
        两边不会出现「应用已经放弃、容器还认为自己没起来」的分歧。
        """
        url = f"{self._get_url()}/embed"
        deadline = time.monotonic() + self.config.startup_timeout
        attempt = 0
        # 探测失败时记录状态码或异常名，两种类型都要允许
        status: int | str = ""

        while True:
            attempt += 1
            try:
                response = httpx.post(url, json={"inputs": "ready"}, timeout=10)
                if response.status_code == 200:
                    logger.info(f"Embedding 服务已就绪，共探测 {attempt} 次")
                    return
                status = response.status_code
            except Exception as exc:
                status = type(exc).__name__

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Embedding 服务 {self.config.startup_timeout:.0f}s 内未就绪，"
                    f"最后状态：{status}，地址：{url}"
                )
            # 每 5 次探测输出一次进度，避免刷屏
            if attempt % 5 == 1:
                logger.info(
                    f"等待 Embedding 服务就绪（第 {attempt} 次探测，状态 {status}）"
                )
            time.sleep(self.probe_interval)

    def _check_served_model(self):
        """校验容器实际加载的模型和配置声明一致

        配置里的 model 只是客户端标识：它被设给 InferenceClient 之后，
        client 又被换成指向本地 /embed 的实例，模型名不会出现在任何请求里。
        真正产出向量的是容器启动时 MODEL_ID 加载的模型。

        集合名由配置的模型名派生，所以这里用 TEI /info 的 model_id 对齐一次。
        不一致时集合名和集合内容会指向不同的模型，必须直接报错。
        拿不到 /info（旧版 TEI）时打告警跳过，不阻断启动。
        """
        url = f"{self._get_url()}/info"
        try:
            response = httpx.get(url, timeout=10)
            response.raise_for_status()
            served_model = response.json().get("model_id")
        except Exception as exc:
            logger.warning(
                f"无法从 {url} 读取模型标识（{type(exc).__name__}: {exc}），"
                "跳过模型一致性校验。集合名仍按配置 embedding.model 生成"
            )
            return

        if not served_model:
            logger.warning(f"{url} 没有返回 model_id，跳过模型一致性校验")
            return

        self.model_id = str(served_model)
        served_slug = model_slug(self.model_id)
        declared_slug = model_slug(self.config.model)
        if served_slug != declared_slug:
            raise RuntimeError(
                f"Embedding 服务实际加载的模型是 {self.model_id}（短名 {served_slug}），"
                f"配置 embedding.model 声明的是 {self.config.model}（短名 {declared_slug}）。"
                "集合名按配置生成，不一致会让集合名和集合里的向量来自不同模型。"
                "把 conf/app_config.yaml 的 embedding.model 改成和服务端一致，"
                "或者把容器换回声明里的模型。"
            )
        logger.info(f"Embedding 服务模型校验通过：{self.model_id}")

    def init(self) -> None:
        """显式初始化客户端，避免模块导入时立即建立外部连接"""
        self._wait_until_ready()
        self._check_served_model()

        # LangChain 的 model 参数使用模型 ID，本地 TEI 地址交给底层推理客户端。
        client = RetryingEndpointEmbeddings(model=self.config.model)
        endpoint_url = f"{self._get_url()}/embed"
        client.client = InferenceClient(model=endpoint_url)
        client.async_client = AsyncInferenceClient(model=endpoint_url)
        self._client = client


# 模块级单例，供整个项目复用同一套 Embedding 客户端管理器
embedding_client_manager = EmbeddingClientManager(app_config.embedding)


if __name__ == "__main__":
    embedding_client_manager.init()
    client = embedding_client_manager.client

    async def test():
        """执行一次最小化向量化调用，验证服务是否可用"""
        text = "What is deep learning?"
        query_result = await client.aembed_query(text)
        print(query_result[:3])

    asyncio.run(test())
