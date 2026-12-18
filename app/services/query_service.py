"""
问数查询服务

负责把 API 层传入的自然语言问题转换成一次 LangGraph 工作流执行：
创建初始 State、组装 Runtime Context、消费 graph.astream 的流式输出，
并统一包装成 SSE 文本返回给路由层。
"""

import asyncio
import json

from langchain_huggingface import HuggingFaceEndpointEmbeddings

from app.agent.context import DataAgentContext
from app.agent.eval_trace import log_stage
from app.agent.graph import graph
from app.agent.state import new_agent_state
from app.conf.app_config import app_config
from app.core.deadline import Deadline, DeadlineExceeded
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.repositories.qdrant.table_qdrant_repository import TableQdrantRepository


class QueryService:
    """封装一次问数查询所需的业务编排逻辑"""

    def __init__(
        self,
        meta_mysql_repository: MetaMySQLRepository,
        embedding_client: HuggingFaceEndpointEmbeddings,
        dw_mysql_repository: DWMySQLRepository,
        column_qdrant_repository: ColumnQdrantRepository,
        metric_qdrant_repository: MetricQdrantRepository,
        table_qdrant_repository: TableQdrantRepository,
        value_es_repository: ValueESRepository,
    ):
        # MySQL 仓储分别负责元数据补全和真实数仓环境信息读取
        self.meta_mysql_repository = meta_mysql_repository
        self.dw_mysql_repository = dw_mysql_repository

        # 召回链路依赖的向量检索、Embedding 和全文检索能力由依赖层注入
        self.embedding_client = embedding_client
        self.column_qdrant_repository = column_qdrant_repository
        self.metric_qdrant_repository = metric_qdrant_repository
        self.table_qdrant_repository = table_qdrant_repository
        self.value_es_repository = value_es_repository

    async def query(self, query: str):
        """执行一次问数工作流，并逐段产出 SSE 消息

        每次请求创建一个 Deadline。总预算由 asyncio.timeout 兜底：
        下游客户端各自的重试参数都必须在总预算之内，超时就终止并明确告知，
        而不是等浏览器或网关先断开、服务端协程还在重试。
        """
        budget = app_config.request_budget
        deadline = Deadline(budget.total, budget.stage_budgets())

        # State 只放会被图节点读写和合并的业务数据，外部工具对象不塞进 State
        state = new_agent_state(query)
        # Context 保存本次图执行需要复用的外部依赖，节点通过 runtime.context 读取
        context = DataAgentContext(
            column_qdrant_repository=self.column_qdrant_repository,
            embedding_client=self.embedding_client,
            metric_qdrant_repository=self.metric_qdrant_repository,
            table_qdrant_repository=self.table_qdrant_repository,
            value_es_repository=self.value_es_repository,
            meta_mysql_repository=self.meta_mysql_repository,
            dw_mysql_repository=self.dw_mysql_repository,
            deadline=deadline,
        )
        try:
            # 总预算是硬上限。节点的阶段检查负责提前收尾，这里是最后一道
            async with asyncio.timeout(budget.total):
                # stream_mode="custom" 对应节点内部 writer(...) 写出的进度消息
                async for chunk in graph.astream(
                    input=state, context=context, stream_mode="custom"
                ):
                    # SSE 要求每条消息以 data: 开头，并以两个换行符结束
                    # ensure_ascii=False 保留中文进度文案，default=str 兜底处理日期等非 JSON 类型
                    yield f"data: {json.dumps(chunk, ensure_ascii=False, default=str)}\n\n"
        except TimeoutError:
            # 流式接口已经开始返回后不能再改 HTTP 状态码，因此把异常也包装成一条 SSE 消息
            error = {
                "type": "error",
                "message": f"请求超过总预算 {budget.total:g} 秒，已终止",
            }
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except DeadlineExceeded as e:
            error = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        except Exception as e:
            # 流式接口已经开始返回后不能再改 HTTP 状态码，因此把异常也包装成一条 SSE 消息
            error = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(error, ensure_ascii=False, default=str)}\n\n"
        finally:
            log_stage("request", deadline.elapsed())
