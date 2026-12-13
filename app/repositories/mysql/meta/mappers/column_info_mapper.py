"""
ColumnInfo 映射器

负责在字段元数据业务实体和 ORM 模型之间做转换，使字段入库过程保持
“业务实体 -> Mapper -> ORM 模型”的清晰分层
"""

from app.entities.column_info import ColumnInfo
from app.models.column_info import ColumnInfoMySQL


class ColumnInfoMapper:
    """负责 `ColumnInfo` 与 `ColumnInfoMySQL` 之间的双向转换"""

    @staticmethod
    def to_entity(column_info_mysql: ColumnInfoMySQL) -> ColumnInfo:
        """把 ORM 模型转换回字段业务实体

        ORM 列在 ``meta.sql`` 里已经加了 NOT NULL；这里仍做兜底，
        是为了兼容约束生效前建出来的旧库，以及手工写入的脏数据。
        否则一个 NULL 会一路进到提示词里，表现为模型上下文缺字段。
        """
        return ColumnInfo(
            id=column_info_mysql.id,
            name=column_info_mysql.name or "",
            type=column_info_mysql.type or "",
            role=column_info_mysql.role or "",
            examples=column_info_mysql.examples or [],
            description=column_info_mysql.description or "",
            alias=column_info_mysql.alias or [],
            table_id=column_info_mysql.table_id or "",
        )

    @staticmethod
    def to_model(column_info: ColumnInfo) -> ColumnInfoMySQL:
        """把字段业务实体转换成 ORM 模型用于持久化

        逐字段显式映射，不用 `**asdict(实体)`：
        - 实体或 ORM 任一侧增删字段，这里必须同步修改，改的时候能看见
        - examples / alias 需要类型转换时，这一层有位置写（`**` 没有）
        - asdict 会深拷贝，映射结果和原实体各自独立，语义容易误读
        """
        return ColumnInfoMySQL(
            id=column_info.id,
            name=column_info.name,
            type=column_info.type,
            role=column_info.role,
            examples=column_info.examples,
            description=column_info.description,
            alias=column_info.alias,
            table_id=column_info.table_id,
        )
