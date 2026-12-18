"""
指标元数据业务实体

用于表达一个业务指标的名称 说明 别名以及它依赖的底层字段
后续写入 Meta MySQL 和 Qdrant 时都会复用这份统一的业务对象
"""

from dataclasses import dataclass


@dataclass
class MetricInfo:
    """系统内部统一使用的指标元数据表达"""

    id: str
    name: str
    description: str
    # 指标依赖的底层字段列表，例如 GMV 依赖 fact_order.order_amount
    relevant_columns: list[str]
    alias: list[str]
    # 业务域：交易域 / 商品域 / 用户域 / 公共域
    domain: str = ""
    # 结构化口径。三者齐备时由程序拼 SQL，不经过模型；
    # 缺任意一个就回退到自然语言路径，由模型理解 description。
    type: str | None = None
    expr: str | None = None
    filters: list[str] | None = None
