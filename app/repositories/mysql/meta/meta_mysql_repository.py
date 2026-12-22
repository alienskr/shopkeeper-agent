"""
元数据库 MySQL 仓储

这一层对应文档里的 Meta Repository，负责接收业务实体并落到 Meta MySQL
Repository 自身只关心“如何写入”，而“哪些写操作要放在同一笔事务里”，由 Service 层统一决定

表 字段 指标和字段指标关系都会先以业务实体流转，再在这里统一转成 ORM 模型
问数链路运行时也会从这里读取元数据，用来把召回到的 id 补齐成完整实体
"""

from sqlalchemy import delete, select, tuple_
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.entities.column_info import ColumnInfo
from app.entities.column_metric import ColumnMetric
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.models.build_state import BuildStateMySQL
from app.models.column_info import ColumnInfoMySQL
from app.models.column_metric import ColumnMetricMySQL
from app.models.metric_info import MetricInfoMySQL
from app.models.table_info import TableInfoMySQL
from app.repositories.mysql.meta.mappers.column_info_mapper import ColumnInfoMapper
from app.repositories.mysql.meta.mappers.column_metric_mapper import ColumnMetricMapper
from app.repositories.mysql.meta.mappers.metric_info_mapper import MetricInfoMapper
from app.repositories.mysql.meta.mappers.table_info_mapper import TableInfoMapper


class MetaMySQLRepository:
    """负责把元数据业务实体持久化到 Meta MySQL"""

    def __init__(self, session: AsyncSession):
        self.session = session

    @staticmethod
    def _to_rows(models: list) -> list[dict]:
        """把 ORM 模型列表转成 upsert 需要的行字典

        这里不用 dataclasses.asdict：入参是 SQLAlchemy 模型而不是 dataclass。
        按 __table__.columns 逐列取值，也能保证行字典的键和表结构严格一致。
        """
        return [
            {
                column.name: getattr(model, column.name)
                for column in model.__table__.columns
            }
            for model in models
        ]

    async def _upsert(self, model_cls, rows: list[dict]):
        """按主键冲突则更新的语义批量写入，保证构建脚本可以重复执行

        主键是代码显式赋的（表名 / 表名.字段名 / 指标名），重跑时一定和已有行冲突，
        所以这里不能用 add_all（只做 INSERT），必须走 ON DUPLICATE KEY UPDATE。
        除了主键之外的所有列都参与更新，否则改了配置里的描述再构建，
        MySQL 里留的还是旧值，会和 Qdrant 里的新向量不一致。
        """
        if not rows:
            return

        stmt = insert(model_cls).values(rows)
        # 主键列不参与更新，其余列都用本次写入的值覆盖
        update_columns = {
            column.name: stmt.inserted[column.name]
            for column in model_cls.__table__.columns
            if not column.primary_key
        }
        if not update_columns:
            # 纯关联表（如 column_metric）所有列都是主键，没有业务列可更新。
            # ON DUPLICATE KEY UPDATE 不允许空字典，这里用主键自赋值做 no-op：
            # 冲突时匹配到已有行、把它更新成自己，等价于「已存在就跳过」。
            update_columns = {
                column.name: stmt.inserted[column.name]
                for column in model_cls.__table__.columns
            }
        await self.session.execute(stmt.on_duplicate_key_update(**update_columns))

    async def save_table_infos(self, table_infos: list[TableInfo]):
        """批量保存表元数据。输入仍然是业务实体，而不是 ORM 模型"""
        models = [TableInfoMapper.to_model(table_info) for table_info in table_infos]
        await self._upsert(TableInfoMySQL, self._to_rows(models))

    async def save_column_infos(self, column_infos: list[ColumnInfo]):
        """批量保存字段元数据。实体到模型的转换统一通过 Mapper 完成"""
        models = [
            ColumnInfoMapper.to_model(column_info) for column_info in column_infos
        ]
        await self._upsert(ColumnInfoMySQL, self._to_rows(models))

    async def save_metric_infos(self, metric_infos: list[MetricInfo]):
        """批量保存指标元数据。指标本身和字段关联关系分开写入"""
        models = [
            MetricInfoMapper.to_model(metric_info) for metric_info in metric_infos
        ]
        await self._upsert(MetricInfoMySQL, self._to_rows(models))

    async def save_column_metrics(self, column_metrics: list[ColumnMetric]):
        """批量保存字段与指标的关联关系"""
        models = [
            ColumnMetricMapper.to_model(column_metric)
            for column_metric in column_metrics
        ]
        await self._upsert(ColumnMetricMySQL, self._to_rows(models))

    async def get_column_info_by_id(self, id: str) -> ColumnInfo | None:
        """按字段 id 查询字段元数据，供召回信息合并阶段补齐字段上下文"""

        column_info: ColumnInfoMySQL | None = await self.session.get(
            ColumnInfoMySQL, id
        )
        if column_info:
            return ColumnInfoMapper.to_entity(column_info)
        else:
            return None

    async def get_column_infos_by_ids(self, ids: list[str]) -> list[ColumnInfo]:
        """按字段 id 批量查询，合并阶段补齐指标依赖和取值命中字段时避免 N+1"""
        if not ids:
            return []
        stmt = select(ColumnInfoMySQL).where(ColumnInfoMySQL.id.in_(ids))
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_table_info_by_id(self, id: str) -> TableInfo | None:
        """按表 id 查询表元数据，最终组装成提示词里的表结构信息"""

        table_info: TableInfoMySQL | None = await self.session.get(TableInfoMySQL, id)
        if table_info:
            return TableInfoMapper.to_entity(table_info)
        else:
            return None

    async def get_table_infos_by_ids(self, table_ids: list[str]) -> list[TableInfo]:
        """按表 id 批量查询表元数据，避免合并阶段每张候选表查一次库"""
        if not table_ids:
            return []
        stmt = select(TableInfoMySQL).where(TableInfoMySQL.id.in_(table_ids))
        result = await self.session.scalars(stmt)
        return [TableInfoMapper.to_entity(model) for model in result.all()]

    async def get_key_columns_by_table_id(self, table_id: str) -> list[ColumnInfo]:
        """查询指定表的主外键字段，避免 Join 关键字段被向量召回漏掉"""

        # 主外键字段用于后续生成 join 条件，不能完全依赖向量召回命中
        # 这里走 ORM 查询而不是裸 SQL：column_info 的 examples / alias 是 JSON 列，
        # 只有带上 ORM 列类型信息，SQLAlchemy 才会把 JSON 字符串反序列化成 list，
        # 和 get_column_info_by_id() 保持一致的返回值形态
        stmt = select(ColumnInfoMySQL).where(
            ColumnInfoMySQL.table_id == table_id,
            ColumnInfoMySQL.role.in_(("primary_key", "foreign_key")),
        )
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_key_columns_by_table_ids(
        self, table_ids: list[str]
    ) -> list[ColumnInfo]:
        """按表范围批量查询主外键字段，避免每张候选表一次数据库往返"""
        if not table_ids:
            return []
        stmt = select(ColumnInfoMySQL).where(
            ColumnInfoMySQL.table_id.in_(table_ids),
            ColumnInfoMySQL.role.in_(("primary_key", "foreign_key")),
        )
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_columns_by_roles(
        self, table_ids: list[str], roles: tuple[str, ...]
    ) -> list[ColumnInfo]:
        """按表范围和字段角色批量查字段

        用于确定性补齐（第 26 项档 1）：measure 字段和时间字段数量少、
        漏掉的代价大，直接全量补进候选池，不依赖向量召回是否命中。

        一次查多张表，避免每表一次往返。表范围限定在候选表内：
        用户问题没涉及的表不该被补进来。
        """
        if not table_ids or not roles:
            return []

        stmt = select(ColumnInfoMySQL).where(
            ColumnInfoMySQL.table_id.in_(table_ids),
            ColumnInfoMySQL.role.in_(roles),
        )
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_build_state(self, config_path: str) -> BuildStateMySQL | None:
        """读取某份配置上一次构建的状态，用于配置级变更检测"""
        return await self.session.get(BuildStateMySQL, config_path)

    async def save_build_state(
        self, config_path: str, config_hash: str, built_at, status: str
    ):
        """记录本次构建结果，成功和失败都落库，失败也能看到配置曾变动过"""
        stmt = insert(BuildStateMySQL).values(
            config_path=config_path,
            config_hash=config_hash,
            built_at=built_at,
            status=status,
        )
        # inserted 必须取自同一个 stmt，另起一个 insert() 会得到另一个 SQL 对象
        await self.session.execute(
            stmt.on_duplicate_key_update(
                config_hash=stmt.inserted.config_hash,
                built_at=stmt.inserted.built_at,
                status=stmt.inserted.status,
            )
        )

    async def get_all_column_infos(self) -> list[ColumnInfo]:
        """取回库里已有的全部字段元数据

        用于「只更新指标、不声明 tables」的场景：
        此时本次构建没有产生 column_infos，指标依赖字段的存在性校验
        只能以库里已有的数据为准，跳过会让最重要的那道防线失效。
        """
        # 走 ORM 查询而不是裸 SQL：examples / alias 是 JSON 列，
        # 需要带上列类型信息才能反序列化成 list
        stmt = select(ColumnInfoMySQL)
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_column_ids_by_table_ids(self, table_ids: list[str]) -> list[str]:
        """取回指定表下已有的全部字段 id，用于算出哪些字段已经从配置里删掉"""
        if not table_ids:
            return []
        stmt = select(ColumnInfoMySQL.id).where(ColumnInfoMySQL.table_id.in_(table_ids))
        result = await self.session.scalars(stmt)
        return list(result.all())

    async def delete_column_infos(self, column_ids: list[str], batch_size: int = 500):
        """按 id 删除字段元数据，只删除调用方明确算出的差集，不做全表扫描"""
        for i in range(0, len(column_ids), batch_size):
            await self.session.execute(
                delete(ColumnInfoMySQL).where(
                    ColumnInfoMySQL.id.in_(column_ids[i : i + batch_size])
                )
            )

    async def get_column_metrics_by_metric_ids(
        self, metric_ids: list[str]
    ) -> list[ColumnMetric]:
        """取回指定指标下已有的字段关联关系，用于算出哪些关联已经从配置里删掉"""
        if not metric_ids:
            return []
        stmt = select(ColumnMetricMySQL).where(
            ColumnMetricMySQL.metric_id.in_(metric_ids)
        )
        result = await self.session.scalars(stmt)
        return [ColumnMetricMapper.to_entity(model) for model in result.all()]

    async def delete_column_metrics(
        self, pairs: list[tuple[str, str]], batch_size: int = 500
    ):
        """按 (column_id, metric_id) 联合主键删除关联关系"""
        if not pairs:
            return
        stmt = delete(ColumnMetricMySQL)
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            await self.session.execute(
                stmt.where(
                    tuple_(
                        ColumnMetricMySQL.column_id, ColumnMetricMySQL.metric_id
                    ).in_(batch)
                )
            )

    async def get_all_table_ids(self) -> list[str]:
        """列出库里已有的全部表 id，只有 --prune 全量对账时才使用"""
        result = await self.session.scalars(select(TableInfoMySQL.id))
        return list(result.all())

    async def get_all_metric_ids(self) -> list[str]:
        """列出库里已有的全部指标 id，只有 --prune 全量对账时才使用"""
        result = await self.session.scalars(select(MetricInfoMySQL.id))
        return list(result.all())

    async def delete_table_infos(self, table_ids: list[str]):
        """删除表元数据，仅在全量对账模式下清理配置里已移除的表"""
        if not table_ids:
            return
        await self.session.execute(
            delete(TableInfoMySQL).where(TableInfoMySQL.id.in_(table_ids))
        )

    async def delete_metric_infos(self, metric_ids: list[str]):
        """删除指标元数据，仅在全量对账模式下清理配置里已移除的指标"""
        if not metric_ids:
            return
        await self.session.execute(
            delete(MetricInfoMySQL).where(MetricInfoMySQL.id.in_(metric_ids))
        )
