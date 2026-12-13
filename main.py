"""
FastAPI 应用入口

负责创建后端应用实例，注册应用生命周期函数，并把各业务模块中的 router
挂载到同一个 app 上。HTTP 请求会先进入这里创建的 app，再按路由分发到
具体的接口处理函数。
"""

import uuid

from fastapi import FastAPI, Request

from app.api.lifespan import lifespan
from app.api.routers.query_router import query_router
from app.core.context import request_id_ctx_var

# lifespan 交给 FastAPI 管理，用于在服务启动和关闭时统一初始化与释放外部客户端
app = FastAPI(lifespan=lifespan)

# 把查询路由注册进应用；没有挂载时，/docs 和真实 HTTP 请求都访问不到该接口
app.include_router(query_router)
# app.include_router(query_router_test)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    # token 记录 set 之前的值，请求结束后精确回滚。
    # 原来只 set 不 reset，依赖「uvicorn 每个请求独立 Task」这个框架实现细节；
    # 上下文复用时（直接调 ASGI、嵌套 app、测试共用事件循环）会读到上一条的值
    token = request_id_ctx_var.set(str(uuid.uuid4()))
    try:
        response = await call_next(request)
        return response
    finally:
        request_id_ctx_var.reset(token)
