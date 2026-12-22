"""
TableInfo 映射器

负责在表元数据业务实体和 ORM 模型之间做双向转换，让 Service/Repository
不需要直接操作 SQLAlchemy 模型
"""

from app.entities.table_info import TableInfo
from app.models.table_info import TableInfoMySQL


class TableInfoMapper:
    """负责 `TableInfo` 与 `TableInfoMySQL` 之间的双向转换"""

    @staticmethod
    def to_entity(table_info_mysql: TableInfoMySQL) -> TableInfo:
        """把 ORM 模型还原成业务实体，便于上层业务逻辑继续流转

        ORM 列在 ``meta.sql`` 里已经加了 NOT NULL；这里仍做兜底，
        兼容约束生效前建出来的旧库和手工写入的脏数据。
        """
        return TableInfo(
            id=table_info_mysql.id,
            name=table_info_mysql.name or "",
            role=table_info_mysql.role or "",
            domain=table_info_mysql.domain or "",
            description=table_info_mysql.description or "",
            priority=table_info_mysql.priority or 0,
        )

    @staticmethod
    def to_model(table_info: TableInfo) -> TableInfoMySQL:
        """把业务实体转换成 ORM 模型，交给 SQLAlchemy 托管

        逐字段显式映射：字段增删时强制在这里同步，避免 `**asdict`
        静默写入 NULL 或到构建阶段才抛 TypeError。
        """
        return TableInfoMySQL(
            id=table_info.id,
            name=table_info.name,
            role=table_info.role,
            domain=table_info.domain,
            description=table_info.description,
            priority=table_info.priority,
        )
