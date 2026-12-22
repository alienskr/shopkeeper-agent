"""
元数据知识构建配置

定义 meta_config.yaml 在程序中的结构，这份配置不描述底层基础设施
而是描述一次元数据知识构建要处理哪些表 哪些字段 和哪些指标，脚本入口会先读取 YAML
再把内容转换成这里定义的 dataclass 对象，后续服务层就可以按统一结构完成元数据同步
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ColumnConfig:
    """
    单个字段的同步配置
    描述字段的业务角色 说明 别名以及是否同步字段值
    """

    name: str
    role: str
    description: str
    alias: list[str]
    sync: bool


@dataclass
class TableConfig:
    """
    单张表及其字段列表的同步配置
    一张表下面会继续声明需要纳入知识库的字段列表
    priority 是表级热点优先级，供表级向量路由加权，默认 0
    """

    name: str
    role: str
    domain: str
    description: str
    columns: list[ColumnConfig]
    priority: int = 0


@dataclass
class MetricConfig:
    """
    单个指标的同步配置
    用来描述指标和底层字段之间的关联关系
    """

    name: str
    description: str
    # 业务域：交易域 / 商品域 / 用户域 / 公共域，按域过滤候选表和指标的基础字段
    domain: str
    relevant_columns: list[str]
    alias: list[str]

    # ---- 结构化口径（可选）----
    # 三项都填了才走模板生成，否则回退到「把 description 交给模型」的自然语言路径。
    # 目的是把公式从自然语言里拿出来，避免同一个问题两次生成不同的 SQL。

    # 聚合方式。用 str 而不是 Literal：以后加 ratio / window 等类型时
    # 不需要改这里的类型标注，合法性统一交给 metric_validator 校验。
    type: str | None = None
    # 聚合表达式，通常是字段 id，例如 fact_order.order_amount
    expr: str | None = None
    # 固定过滤条件，平铺字符串列表，例如 "fact_order.order_status = 'paid'"
    # 不引入嵌套结构：比率类的分子分母等它真的出现时再加 components 字段
    filters: list[str] | None = None

    # 语义一致性校验（名称描述 vs 依赖字段）的豁免原因。
    # 三种状态严格区分：
    # - 不写该字段 -> None -> 正常参与校验
    # - 写具体原因 -> 跳过语义校验，同时在配置里留下豁免理由
    # - 写空串或纯空白 -> 报错「豁免必须填写具体原因」，防止开了开关却没说明
    semantic_exempt_reason: str | None = None


@dataclass
class MetaConfig:
    """
    元数据知识构建总配置
    tables 和 metrics 都允许为空 便于分阶段只构建其中一部分
    """

    tables: Optional[list[TableConfig]] = None
    metrics: Optional[list[MetricConfig]] = None
