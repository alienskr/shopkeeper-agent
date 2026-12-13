"""
MetricInfo 映射器

虽然本章重点是表与字段入库，但指标元数据也沿用同样的分层约定：
先以业务实体表达，再通过 Mapper 转成 ORM 模型
"""

from app.entities.metric_info import MetricInfo
from app.models.metric_info import MetricInfoMySQL


class MetricInfoMapper:
    """负责 `MetricInfo` 与 `MetricInfoMySQL` 之间的双向转换"""

    @staticmethod
    def to_entity(model: MetricInfoMySQL) -> MetricInfo:
        """把指标 ORM 模型转换为业务实体"""
        return MetricInfo(
            id=model.id,
            name=model.name,
            description=model.description,
            relevant_columns=model.relevant_columns,
            alias=model.alias,
            type=model.type,
            expr=model.expr,
            filters=model.filters,
        )

    @staticmethod
    def to_model(entity: MetricInfo) -> MetricInfoMySQL:
        """把指标业务实体转换为 ORM 模型

        逐字段显式映射。指标的结构化口径（type / expr / filters）是近期
        扩展出来的字段，`**asdict` 在两侧字段不一致时只会静默写 NULL。
        """
        return MetricInfoMySQL(
            id=entity.id,
            name=entity.name,
            description=entity.description,
            relevant_columns=entity.relevant_columns,
            alias=entity.alias,
            type=entity.type,
            expr=entity.expr,
            filters=entity.filters,
        )
