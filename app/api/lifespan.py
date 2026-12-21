"""FastAPI 应用生命周期管理

负责在服务启动时初始化外部客户端，在服务关闭时释放连接资源。
这些客户端是应用级资源，适合在 lifespan 中创建一次并复用，而不是每个请求
重复初始化。

启动阶段除了创建客户端，还要对每个依赖发一次真实请求：
Qdrant / ES / MySQL 的客户端构造都是惰性的，只 new 对象不建立连接，
「启动成功」不代表任何外部服务可用。问题会推迟到第一个用户请求，
表现为召回降级或 SQL 报错，根因要翻日志。
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import (
    dw_mysql_client_manager,
    meta_mysql_client_manager,
)
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.clients.reranker_client_manager import reranker_client_manager
from app.core.context import request_id_ctx_var
from app.core.log import logger
from app.core.model_identity import current_model_slug, probe_dimension
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.repositories.qdrant.table_qdrant_repository import TableQdrantRepository


async def _probe_mysql(manager, name: str):
    """发一条 select 1，验证连接池、账号密码和库都可用

    只检查 engine 对象存在没有意义：SQLAlchemy 的连接池是惰性的，
    账号错、库不存在、服务没起，都要到第一次真正执行 SQL 才发现。
    """
    async with manager.session_factory() as session:
        await session.execute(text("select 1"))
    logger.info(f"依赖探测通过：{name}")


async def _probe_optional(name: str, probe) -> bool:
    """探测可降级依赖，失败只告警不阻断启动"""
    try:
        await probe()
    except Exception as exc:
        logger.warning(
            f"依赖探测失败：{name} 不可用（{type(exc).__name__}: {exc}）。"
            "服务继续启动，相关召回会走降级路径"
        )
        return False
    logger.info(f"依赖探测通过：{name}")
    return True


async def _probe_dependencies() -> bool:
    """启动时对每个依赖发一次真实请求，返回 Qdrant 是否可用

    失败分两级，按「缺了它服务还剩多少能力」判断：
    - 致命：meta / dw MySQL。拿不到表结构、取数失败，每个请求都会失败，
      起一个注定失败的服务只会浪费用户时间，直接拒绝启动
    - 可降级：Qdrant / ES。召回能力下降，但链路还能给出带降级标记的结果，
      告警放行

    TEI 的探测已经在 embedding_client_manager.init() 里，失败同样拒绝启动。
    """
    fatal_probes = (
        ("meta MySQL", _probe_mysql(meta_mysql_client_manager, "meta MySQL")),
        ("dw MySQL", _probe_mysql(dw_mysql_client_manager, "dw MySQL")),
    )
    failures: list[str] = []
    for name, probe in fatal_probes:
        try:
            await probe
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("启动失败，以下致命依赖不可用：\n" + "\n".join(failures))

    qdrant_ok = await _probe_optional(
        "Qdrant", lambda: qdrant_client_manager.client.get_collections()
    )
    await _probe_optional("ES", lambda: es_client_manager.client.ping())
    # reranker 是可选依赖：模型 warmup 未完成或容器没起时，rerank 节点会跳过
    await _probe_optional("Reranker", lambda: reranker_client_manager.client.ping())
    return qdrant_ok


async def _verify_knowledge_base():
    """启动时确认集合和当前 Embedding 模型对得上

    在线链路不经过构建脚本，集合维度、集合名和 point 上的模型标记是否一致，
    只有启动时检查才来得及。放到每个请求里做等于每次多几次 RPC，
    而模型变化必然伴随进程重启，启动查一次足够。

    用 verify 模式：集合不存在直接报错，避免悄悄建一个空集合，
    让所有召回都变成无声的空结果。

    这里和依赖探测是两类判断：Qdrant 连得上但内容不一致，属于配置错误，
    任何时候都应该拒绝启动，不随 Qdrant 的可用性分级放松。
    """
    size = await probe_dimension(embedding_client_manager.client)
    model = current_model_slug()
    logger.info(f"启动校验：Embedding 维度 {size}，模型短名 {model}")

    repositories = (
        ColumnQdrantRepository(qdrant_client_manager.client),
        MetricQdrantRepository(qdrant_client_manager.client),
        TableQdrantRepository(qdrant_client_manager.client),
    )
    for repository in repositories:
        await repository.ensure_collection(size, mode="verify")
        stale = await repository.count_stale_model(model)
        if stale:
            raise RuntimeError(
                f"集合 {repository.collection_name} 里有 {stale} 个点不是"
                f"当前模型（{model}）产出的。集合名和内容对不上，"
                "需要用当前模型重新构建知识库。"
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理应用启动和关闭两个阶段的外部资源"""

    # 启动阶段不属于任何请求，用进程标识代替默认的 system：
    # 多 worker 或多次重启后，能从日志里分清是哪个进程的启动记录
    request_id_ctx_var.set(f"boot-{os.getpid()}")

    # 启动阶段：先建立各类外部服务客户端，后续依赖函数会从 manager 中取已初始化对象
    qdrant_client_manager.init()
    es_client_manager.init()
    reranker_client_manager.init()
    meta_mysql_client_manager.init()
    dw_mysql_client_manager.init()

    # MySQL 先探测：它是致命依赖，尽快失败，不用等 TEI 的长启动
    qdrant_ok = await _probe_dependencies()

    # TEI 初始化自带 readiness probe，失败抛错、拒绝启动
    embedding_client_manager.init()

    # Qdrant 可用才做一致性校验；不可用时已经降级放行，跳过避免连不上又抛一次
    if qdrant_ok:
        await _verify_knowledge_base()
    else:
        logger.warning("Qdrant 不可用，跳过知识库一致性校验；召回结果会缺失")

    # yield 之前是启动逻辑，yield 之后是关闭逻辑；中间阶段由 FastAPI 正常处理请求
    yield

    # 关闭阶段：按应用级资源统一释放连接，避免进程退出前留下未关闭的网络连接
    await qdrant_client_manager.close()
    await es_client_manager.close()
    await reranker_client_manager.close()
    await meta_mysql_client_manager.close()
    await dw_mysql_client_manager.close()
