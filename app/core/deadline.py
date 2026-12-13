"""请求级时间预算

一次问数请求的耗时上限不能由各个客户端各自决定。Embedding 单独就能重试
62 秒，Qdrant 4.5 秒，ES 3 次默认重试，这些数字单独看都合理，加在一起没有
任何上限。请求一旦卡住，只能等浏览器或网关先断开，服务端协程还在跑。

这里定义两层预算：
- 请求总预算：由 QueryService 在外层用 asyncio.timeout 兜底
- 阶段预算：召回 / 过滤 / SQL 三段各自的上限，阶段内节点在发起外部调用前
  检查剩余时间，不够就不发起

阶段预算不是「每段固定切一块时间然后硬跑完」：节点每次都看还剩多少，
剩余不足时提前收尾。这才不会出现「外层已经取消、里面还在重试」。
"""

import time


class DeadlineExceeded(RuntimeError):
    """当前阶段的预算已经不够发起下一次调用"""

    def __init__(self, stage: str, remaining: float):
        self.stage = stage
        self.remaining = remaining
        super().__init__(f"{stage} 阶段预算耗尽（剩余 {remaining:.1f} 秒）")


class Deadline:
    """一次请求的截止时间，带阶段预算"""

    def __init__(self, total_seconds: float, stage_budgets: dict[str, float] | None = None):
        now = time.monotonic()
        self.started_at = now
        self.expires_at = now + total_seconds
        self.stage_budgets = stage_budgets or {}
        self.stage = ""
        self.stage_started_at = now
        self.stage_expires_at = self.expires_at

    @classmethod
    def disabled(cls) -> "Deadline":
        """不设预算的版本，供评测脚本和本地调试使用

        没有这个版本，所有节点都要写 deadline is None 的分支。
        """
        return cls(float("inf"))

    def begin_stage(self, name: str):
        """进入一个阶段，第一次进入时开始计该阶段的预算

        同一阶段会被多个节点调用（三路召回并行），重复调用不重置计时。
        """
        if self.stage == name:
            return
        now = time.monotonic()
        self.stage = name
        self.stage_started_at = now
        budget = self.stage_budgets.get(name)
        self.stage_expires_at = (
            self.expires_at if budget is None else min(self.expires_at, now + budget)
        )

    def remaining(self) -> float:
        """当前还能用多久，取阶段预算和总预算的较小值"""
        return max(0.0, min(self.expires_at, self.stage_expires_at) - time.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0

    def check(self, needed: float = 0.0, label: str = ""):
        """剩余时间不够一次调用时抛 DeadlineExceeded

        needed 是这次调用大致需要的时间。低于它就不要再发起：发出去也会被
        外层超时或阶段收尾打断，等于白做。
        """
        if self.remaining() <= needed:
            raise DeadlineExceeded(label or self.stage or "request", self.remaining())

    def elapsed(self) -> float:
        return time.monotonic() - self.started_at


def deadline_from(context) -> Deadline:
    """从运行时 Context 取 deadline，没有就用无预算版本"""
    return context.get("deadline") or Deadline.disabled()
