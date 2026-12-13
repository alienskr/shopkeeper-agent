"""后台任务的 request_id 隔离

`asyncio.create_task` 在创建时复制父上下文。请求处理过程中派生出的后台任务，
会把请求的 request_id 一起复制走；请求结束、中间件 reset 之后，后台任务仍然
带着那个已经失效的 id 打日志。日志按 request_id 聚合时就会出现
「请求 X 在 30 秒后还在活动」的假象。

第 61 项修复的是请求自己上下文的写作用域，管不到已经复制出去的子任务。
所有后台任务都应该通过这里创建：在任务自己的上下文里换成 `bg-` 前缀，
原请求 id 只作为普通字段记录，用于关联而不是分组。

用法：

    from app.core.background import spawn_background
    from app.core.context import request_id_ctx_var

    spawn_background(
        write_audit_log(payload),
        origin=request_id_ctx_var.get(),
    )
"""

import asyncio
import uuid
from collections.abc import Coroutine
from typing import Any

from app.core.context import request_id_ctx_var
from app.core.log import logger


def spawn_background(
    coro: Coroutine[Any, Any, Any], *, origin: str = ""
) -> asyncio.Task:
    """在独立的 request_id 上下文里运行一个后台协程

    origin 是发起这次后台工作的请求 id。它只出现在日志正文里：
    如果拿它当 request_id，后台日志会被归到那条请求名下，正是要避免的情况。
    """

    async def runner():
        request_id_ctx_var.set(f"bg-{uuid.uuid4().hex[:8]}")
        if origin:
            logger.info(f"后台任务开始：origin_request={origin}")
        try:
            return await coro
        except Exception:
            # 后台任务没人 await，异常必须在这里记录，否则会静默丢失。
            # CancelledError 继承 BaseException，不会被这里吞掉，取消仍然生效
            logger.exception("后台任务失败")
            return None

    return asyncio.create_task(runner())
