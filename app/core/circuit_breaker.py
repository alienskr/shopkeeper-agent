"""进程级熔断器

重试解决的是「抖一下」，熔断解决的是「真的挂了」。没有熔断，重试会在依赖
已经不可用时继续加压：每个请求都去连接、每次都超时、失败后还重试，恢复窗口
被重试流量挤掉。

最小可用的状态机：
- closed：正常放行。连续失败达到 threshold 次后转 open
- open：冷却期内直接拒绝，一次网络调用都不发
- half-open：冷却结束，只放一个试探请求。成功则 closed，失败则重新 open

只在可降级依赖上使用。MySQL / TEI 这类致命依赖启动阶段就拒绝启动，
运行期也不存在「跳过」这个选项。
"""

import time

from app.core.log import logger


class CircuitOpenError(RuntimeError):
    """依赖已熔断，本次调用被短路"""

    def __init__(self, name: str, retry_after: float):
        self.name = name
        self.retry_after = retry_after
        super().__init__(f"{name} 已熔断，{retry_after:.0f} 秒后重试")


class CircuitBreaker:
    """连续失败 N 次后短路一段时间的熔断器"""

    def __init__(self, name: str, threshold: int = 5, cooldown: float = 30.0):
        self.name = name
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.open_until = 0.0
        # half-open 期间是否已经有试探请求在路上
        self.probe_in_flight = False

    @property
    def state(self) -> str:
        if not self.open_until:
            return "closed"
        if time.monotonic() < self.open_until:
            return "open"
        return "half_open"

    def allow(self) -> bool:
        """当前是否允许发起调用

        half-open 只放一个请求，避免冷却结束后又来一波并发打向还没恢复的服务。
        """
        if not self.open_until:
            return True
        if time.monotonic() < self.open_until:
            return False
        if self.probe_in_flight:
            return False
        self.probe_in_flight = True
        return True

    def guard(self):
        """不允许调用时抛 CircuitOpenError"""
        if not self.allow():
            retry_after = max(0.0, self.open_until - time.monotonic())
            raise CircuitOpenError(self.name, retry_after)

    def record_success(self):
        if self.open_until:
            logger.info(f"{self.name} 熔断恢复")
        self.failures = 0
        self.open_until = 0.0
        self.probe_in_flight = False

    def record_failure(self):
        # 试探失败：不等累计，立刻重新打开
        if self.probe_in_flight:
            self.probe_in_flight = False
            self.open_until = time.monotonic() + self.cooldown
            logger.warning(f"{self.name} 试探失败，继续熔断 {self.cooldown:.0f} 秒")
            return

        # 冷却期内 allow() 已经挡住调用，这里只是防御性返回
        if self.open_until and time.monotonic() < self.open_until:
            return

        self.failures += 1
        if self.failures >= self.threshold:
            self.failures = 0
            self.open_until = time.monotonic() + self.cooldown
            logger.warning(
                f"{self.name} 连续失败 {self.threshold} 次，熔断 {self.cooldown:.0f} 秒"
            )


# 进程级单例。三个都是可降级依赖：MySQL / TEI Embedding 缺了服务直接起不来，
# 不存在运行期「跳过」这个选项，不需要熔断；reranker 不可用时跳过重排即可
qdrant_breaker = CircuitBreaker("Qdrant")
es_breaker = CircuitBreaker("ES")
reranker_breaker = CircuitBreaker("Reranker")
