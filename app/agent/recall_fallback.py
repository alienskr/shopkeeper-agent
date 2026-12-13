"""
召回节点降级辅助

三个召回节点（字段 / 指标 / 取值）是并行分支，任一失败不应该中断整条链路：
字段召回挂了，指标召回的结果仍然有价值；ES 挂了，向量召回还能用。

但降级必须可见。静默降级比直接失败更糟——
失败用户会重试，降级用户会拿着在残缺上下文上生成的错数字做决策。

这个模块只负责构造统一的降级返回值，日志和 SSE 事件由各节点自己发，
因为三个节点的进度步骤名不同。
"""

from app.core.log import logger


def degraded_result(step: str, error: Exception, state_key: str) -> dict:
    """构造召回节点失败时的降级返回值

    参数：
    - step：节点名，用于日志和降级原因
    - error：捕获到的异常
    - state_key：该节点负责写入的 State 字段，降级时写成空列表

    返回值包含空列表、降级标记和原因。degraded_reasons 在 State 上挂了 reducer，
    三路并行失败时会累加而不是互相覆盖。
    """
    reason = f"{step}: {type(error).__name__}: {error}"
    logger.warning(f"{step} 降级，本路召回结果为空。原因：{reason}")
    return {
        state_key: [],
        "degraded": True,
        "degraded_reasons": [reason],
    }
