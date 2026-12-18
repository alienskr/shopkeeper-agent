"""
问数图本地调试入口

直接复用 app.agent.graph 中编译好的 graph，避免测试文件和正式编排漂移
运行前需保证 MySQL Qdrant Elasticsearch Embedding 服务均已启动
"""

import asyncio

from app.agent.context import DataAgentContext
from app.agent.graph import graph
from app.agent.state import new_agent_state
from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import (
    dw_mysql_client_manager,
    meta_mysql_client_manager,
)
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.conf.app_config import app_config
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.repositories.qdrant.table_qdrant_repository import TableQdrantRepository


async def test():
    """跑一次完整的问数链路，打印各节点写出的进度和最终结果"""

    # 先初始化整条链路依赖的外部客户端
    qdrant_client_manager.init()
    embedding_client_manager.init()
    es_client_manager.init()
    meta_mysql_client_manager.init()
    dw_mysql_client_manager.init()

    try:
        # Meta MySQL 补齐元数据，DW MySQL 读取方言 版本并执行最终 SQL
        async with (
            meta_mysql_client_manager.session_factory() as meta_session,
            dw_mysql_client_manager.session_factory() as dw_session,
        ):
            # 节点通过 runtime.context 读取这些外部工具
            context = DataAgentContext(
                column_qdrant_repository=ColumnQdrantRepository(
                    qdrant_client_manager.client
                ),
                metric_qdrant_repository=MetricQdrantRepository(
                    qdrant_client_manager.client
                ),
                table_qdrant_repository=TableQdrantRepository(
                    qdrant_client_manager.client
                ),
                value_es_repository=ValueESRepository(
                    es_client_manager.client, index_name=app_config.es.index_name
                ),
                embedding_client=embedding_client_manager.client,
                meta_mysql_repository=MetaMySQLRepository(meta_session),
                dw_mysql_repository=DWMySQLRepository(dw_session),
            )

            state = new_agent_state("帮我查一下 2023 年 1 月到 3 月的 GMV")

            # stream_mode="custom" 接收各节点通过 runtime.stream_writer 写出的消息
            async for chunk in graph.astream(
                input=state, context=context, stream_mode="custom"
            ):
                print(chunk)
    finally:
        # 无论成功失败都释放连接，避免本地调试时资源悬挂
        await qdrant_client_manager.close()
        await es_client_manager.close()
        await meta_mysql_client_manager.close()
        await dw_mysql_client_manager.close()


if __name__ == "__main__":
    asyncio.run(test())
