"""
元数据知识构建服务

负责组织元数据知识库构建的核心业务流程，位于脚本入口和仓储层之间
一方面接收配置文件，另一方面协调元数据库和数仓查询仓储

当前这条主线已经覆盖表字段入库 字段向量索引 字段取值全文索引
以及指标入库和指标向量索引构建逻辑

构建是可重跑且增量的：
- 配置级：配置文件哈希没变就跳过整次构建（可用 --force 绕过）
- 字段级：按 point payload 里的内容哈希判断，文本没变的点不重新调用 Embedding
- 删除：按 id 差集清理配置里已经移除的别名、字段、指标和取值，范围限定在本次声明的表 / 指标内
"""

import hashlib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from omegaconf import OmegaConf

from app.conf.meta_config import MetaConfig
from app.core.log import logger
from app.core.model_identity import current_model_slug, probe_dimension
from app.core.point_id import (
    KIND_ALIAS,
    KIND_DESC,
    KIND_DOMAIN,
    KIND_NAME,
    build_point_id,
)
from app.core.point_payload import PAYLOAD_CONTENT_HASH, build_payload
from app.entities.column_info import ColumnInfo
from app.entities.column_metric import ColumnMetric
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.entities.value_info import ValueInfo
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.repositories.qdrant.table_qdrant_repository import TableQdrantRepository
from app.services.metric_validator import validate_metrics

# 构建入口只会用到这两种模式：--rebuild 时重建，否则只做一致性校验
BuildMode = Literal["check", "rebuild"]


class MetaKnowledgeService:
    """负责串联元数据知识库构建流程的应用服务"""

    def __init__(
        self,
        meta_mysql_repository: MetaMySQLRepository,
        dw_mysql_repository: DWMySQLRepository,
        column_qdrant_repository: ColumnQdrantRepository,
        embedding_client: HuggingFaceEndpointEmbeddings,
        value_es_repository: ValueESRepository,
        metric_qdrant_repository: MetricQdrantRepository,
        table_qdrant_repository: TableQdrantRepository,
    ):
        # meta repository 负责结构化元数据的落库
        self.meta_mysql_repository: MetaMySQLRepository = meta_mysql_repository
        # dw repository 负责到教学数仓中读取真实表结构和示例值
        self.dw_mysql_repository: DWMySQLRepository = dw_mysql_repository
        # 字段向量集合的创建和写入统一交给 Qdrant Repository
        self.column_qdrant_repository: ColumnQdrantRepository = column_qdrant_repository
        # 向量化动作放在 Service 层
        self.embedding_client: HuggingFaceEndpointEmbeddings = embedding_client
        # 字段值全文索引的写入统一交给 ES Repository
        self.value_es_repository: ValueESRepository = value_es_repository
        # 指标向量集合和字段向量集合分开管理，便于后续按对象类型独立召回
        self.metric_qdrant_repository: MetricQdrantRepository = metric_qdrant_repository
        # 表级向量集合：先召回候选表，再在候选表范围内召回字段
        self.table_qdrant_repository: TableQdrantRepository = table_qdrant_repository
        # 模型输出维度一次构建只探测一次，两个集合共用
        self._probed_size: int | None = None

    @staticmethod
    def _validate_domains(meta_config: MetaConfig):
        """业务域不能为空：按域过滤依赖它，空值会让对象在分域召回时无处可归"""
        missing: list[str] = []
        for table in meta_config.tables or []:
            if not table.domain.strip():
                missing.append(f"表 {table.name}")
        for metric in meta_config.metrics or []:
            if not metric.domain.strip():
                missing.append(f"指标 {metric.name}")
        if missing:
            raise ValueError(f"以下对象未声明业务域 domain：{', '.join(missing)}")

    @staticmethod
    def _validate_priorities(meta_config: MetaConfig):
        """热点优先级不能为负数：负数会让热点表在加权排序里被反向惩罚"""
        invalid = [
            f"表 {table.name}"
            for table in (meta_config.tables or [])
            if table.priority < 0
        ]
        if invalid:
            raise ValueError(f"以下表的 priority 不能为负数：{', '.join(invalid)}")

    async def _save_tables_to_meta_db(
        self, meta_config: MetaConfig
    ) -> tuple[list[TableInfo], list[ColumnInfo]]:
        """把配置里的表字段信息补齐后写入 Meta MySQL"""
        # tables / metrics 在配置里允许为空，统一在这一层收敛成空列表
        tables = meta_config.tables or []
        table_infos: list[TableInfo] = []
        column_infos: list[ColumnInfo] = []

        for table in tables:
            # 先把配置里的表定义整理成业务实体，后面统一交给 Meta Repository 落库
            table_info = TableInfo(
                id=table.name,
                name=table.name,
                role=table.role,
                domain=table.domain.strip(),
                description=table.description,
                priority=table.priority,
            )
            table_infos.append(table_info)

            # 字段类型属于数仓里的真实信息，所以这里仍然要回到 DW 查询
            column_types = await self.dw_mysql_repository.get_column_types(table.name)

            for column in table.columns:
                # 这里只拿少量示例值，目的是让字段元数据更容易被人和模型理解
                column_values = await self.dw_mysql_repository.get_column_values(
                    table.name, column.name
                )
                # 字段 id 使用 table.column 形式，后续在向量索引和全文索引里都会复用
                column_info = ColumnInfo(
                    id=f"{table.name}.{column.name}",
                    name=column.name,
                    type=column_types[column.name],
                    role=column.role,
                    examples=column_values,
                    description=column.description,
                    alias=column.alias,
                    table_id=table.name,
                )
                column_infos.append(column_info)

        await self.meta_mysql_repository.save_table_infos(table_infos)
        await self.meta_mysql_repository.save_column_infos(column_infos)
        await self.meta_mysql_repository.session.commit()

        return table_infos, column_infos

    async def _prune_column_infos(
        self, meta_config: MetaConfig, column_infos: list[ColumnInfo]
    ):
        """清理配置里已经删掉的字段，范围限定在本次声明的表内"""
        tables = meta_config.tables or []
        table_ids = [table.name for table in tables]
        expected_ids = {column_info.id for column_info in column_infos}
        existing_ids = await self.meta_mysql_repository.get_column_ids_by_table_ids(
            table_ids
        )
        stale_ids = [
            column_id for column_id in existing_ids if column_id not in expected_ids
        ]
        if stale_ids:
            await self.meta_mysql_repository.delete_column_infos(stale_ids)
            await self.meta_mysql_repository.session.commit()
            logger.info(f"MySQL 清理失效字段 {len(stale_ids)} 个")

    @staticmethod
    def _build_points(
        entity_id: str,
        entity_payload: dict,
        items: list[tuple[str, str]],
        embedding_model: str,
    ):
        """把一个实体拆成若干个向量点

        items 是 (语义类型, 原始文本) 的列表。原始文本进了 point id 也进了内容哈希，
        所以文本一变，id 和哈希同时变，这个点会被当成新点重新 embedding。
        embedding_model 写进 payload，用于识别哪些点是别的模型算的。
        """
        points: list[dict] = []
        for kind, text in items:
            points.append(
                {
                    "id": build_point_id(entity_id, kind, text),
                    "kind": kind,
                    "embedding_text": text,
                    "payload": build_payload(
                        entity_payload, kind, text, embedding_model
                    ),
                }
            )
        return points

    @staticmethod
    def _column_point_items(column_info: ColumnInfo) -> list[tuple[str, str]]:
        """字段的语义入口：名字、描述、每个别名"""
        return [
            (KIND_NAME, column_info.name),
            (KIND_DESC, column_info.description),
            *[(KIND_ALIAS, alias) for alias in column_info.alias],
        ]

    @staticmethod
    def _metric_point_items(metric_info: MetricInfo) -> list[tuple[str, str]]:
        """指标的语义入口：名字、描述、每个别名"""
        return [
            (KIND_NAME, metric_info.name),
            (KIND_DESC, metric_info.description),
            *[(KIND_ALIAS, alias) for alias in metric_info.alias],
        ]

    @staticmethod
    def _table_point_items(table_info: TableInfo) -> list[tuple[str, str]]:
        """表的语义入口：表名、描述、业务域"""
        return [
            (KIND_NAME, table_info.name),
            (KIND_DESC, table_info.description),
            (KIND_DOMAIN, table_info.domain),
        ]

    async def _sync_points(self, repository, points: list[dict], label: str) -> dict:
        """把点写入 Qdrant，只对内容真的变了的点调用 Embedding

        分四种情况：
        - 库里没有这个 id：新点，必须 embedding
        - 库里有且内容哈希相同、payload 也完全相同：完全跳过，不写也不 embed
        - 库里有且内容哈希相同、payload 有变化：复用旧向量，只更新 payload
        - 库里有但内容哈希不同：文本变了，重新 embedding
        """
        existing = await repository.fetch_payloads([point["id"] for point in points])

        to_embed: list[dict] = []
        to_reuse: list[dict] = []
        skipped = 0
        for point in points:
            old_payload = existing.get(point["id"])
            if old_payload is None:
                to_embed.append(point)
            elif (
                old_payload.get(PAYLOAD_CONTENT_HASH)
                != point["payload"][PAYLOAD_CONTENT_HASH]
            ):
                # 文本变了，旧向量作废
                to_embed.append(point)
            elif old_payload == point["payload"]:
                skipped += 1
            else:
                to_reuse.append(point)

        # 文本没变但 payload 变了，旧向量拿来直接用
        reused_vectors = (
            await repository.fetch_vectors([point["id"] for point in to_reuse])
            if to_reuse
            else {}
        )
        to_reuse = [point for point in to_reuse if point["id"] in reused_vectors]

        new_vectors = await self._embed([point["embedding_text"] for point in to_embed])

        for point, vector in zip(to_embed, new_vectors):
            point["vector"] = vector
        for point in to_reuse:
            point["vector"] = reused_vectors[point["id"]]

        writable = to_embed + to_reuse
        if writable:
            await repository.upsert(
                [point["id"] for point in writable],
                [point["vector"] for point in writable],
                [point["payload"] for point in writable],
            )

        logger.info(
            f"{label}：共 {len(points)} 个点，"
            f"重新 embedding {len(to_embed)} 个，"
            f"复用旧向量 {len(to_reuse)} 个，"
            f"完全跳过 {skipped} 个"
        )
        return {"embedded": len(to_embed), "reused": len(to_reuse), "skipped": skipped}

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        """分批调用 Embedding 服务，控制单次请求大小"""
        embeddings: list[list[float]] = []
        embedding_batch_size = 20
        for i in range(0, len(texts), embedding_batch_size):
            batch_embeddings = await self.embedding_client.aembed_documents(
                texts[i : i + embedding_batch_size]
            )
            embeddings.extend(batch_embeddings)
        return embeddings

    async def _embedding_size(self) -> int:
        """探测 Embedding 模型实际输出的向量维度，本次构建内只探一次

        维度不再从配置读：配置里的数字和容器实际加载的模型没有绑定关系。
        """
        if self._probed_size is None:
            self._probed_size = await probe_dimension(self.embedding_client)
            logger.info(f"Embedding 模型输出维度：{self._probed_size}")
        return self._probed_size

    async def _save_table_info_to_qdrant(
        self,
        meta_config: MetaConfig,
        table_infos: list[TableInfo],
        ensure_mode: BuildMode = "check",
    ):
        """把表元数据推进成向量点，并清理配置里已经删除的点"""
        await self.table_qdrant_repository.ensure_collection(
            await self._embedding_size(), mode=ensure_mode
        )

        points: list[dict] = []
        for table_info in table_infos:
            payload = asdict(table_info)
            points.extend(
                self._build_points(
                    table_info.id,
                    payload,
                    self._table_point_items(table_info),
                    current_model_slug(),
                )
            )

        stats = await self._sync_points(self.table_qdrant_repository, points, "表向量")

        # 删除检测：本次声明的表范围内，库里有但这次算不出来的点是幽灵点
        tables = meta_config.tables or []
        table_ids = [table.name for table in tables]
        existing = await self.table_qdrant_repository.fetch_scope_payloads(table_ids)
        expected_ids = {point["id"] for point in points}
        stale_ids = [point_id for point_id in existing if point_id not in expected_ids]
        if stale_ids:
            await self.table_qdrant_repository.delete_by_ids(stale_ids)
            logger.info(f"Qdrant 清理失效表向量点 {len(stale_ids)} 个")

        actual = await self.table_qdrant_repository.count_by_table_ids(table_ids)
        if actual != len(expected_ids):
            logger.warning(
                f"表向量点数与预期不一致：预期 {len(expected_ids)}，实际 {actual}"
            )
        stats["deleted"] = len(stale_ids)
        return stats

    async def _save_column_info_to_qdrant(
        self,
        meta_config: MetaConfig,
        column_infos: list[ColumnInfo],
        ensure_mode: BuildMode = "check",
    ):
        """把字段元数据推进成向量点，并清理配置里已经删除的点"""
        await self.column_qdrant_repository.ensure_collection(
            await self._embedding_size(), mode=ensure_mode
        )

        points: list[dict] = []
        for column_info in column_infos:
            payload = asdict(column_info)
            points.extend(
                self._build_points(
                    column_info.id,
                    payload,
                    self._column_point_items(column_info),
                    current_model_slug(),
                )
            )

        stats = await self._sync_points(
            self.column_qdrant_repository, points, "字段向量"
        )

        # 删除检测：本表的范围内，库里有但这次算不出来的点就是幽灵点
        tables = meta_config.tables or []
        table_ids = [table.name for table in tables]
        existing = await self.column_qdrant_repository.fetch_scope_payloads(table_ids)
        expected_ids = {point["id"] for point in points}
        stale_ids = [point_id for point_id in existing if point_id not in expected_ids]
        if stale_ids:
            await self.column_qdrant_repository.delete_by_ids(stale_ids)
            # 清理后重新统计，核对实际点数是否和预期一致
            logger.info(f"Qdrant 清理失效字段向量点 {len(stale_ids)} 个")

        actual = await self.column_qdrant_repository.count_by_table_ids(table_ids)
        if actual != len(expected_ids):
            logger.warning(
                f"字段向量点数与预期不一致：预期 {len(expected_ids)}，实际 {actual}"
            )
        stats["deleted"] = len(stale_ids)
        return stats

    async def _save_value_info_to_es(
        self,
        meta_config: MetaConfig,
        column_infos: list[ColumnInfo],
        ensure_mode: BuildMode = "check",
    ):
        """把允许同步的字段真实取值写入 ES，并清理取值里已经消失的文档"""
        await self.value_es_repository.ensure_index(mode=ensure_mode)
        tables = meta_config.tables or []

        # 不是所有字段都要同步真实值，是否同步由配置里的 sync 显式控制
        column2sync: dict[str, bool] = {}
        for table in tables:
            for column in table.columns:
                column2sync[f"{table.name}.{column.name}"] = column.sync

        value_infos: list[ValueInfo] = []
        for column_info in column_infos:
            sync = column2sync[column_info.id]
            if not sync:
                continue
            # 这里拿的是字段真实值全集，不再是第 8 章里的少量 examples
            current_column_values = await self.dw_mysql_repository.get_column_values(
                column_info.table_id, column_info.name, 100000
            )
            value_infos.extend(
                ValueInfo(
                    id=f"{column_info.id}.{current_column_value}",
                    value=current_column_value,
                    column_id=column_info.id,
                )
                for current_column_value in current_column_values
            )

        # 先取现有文档 id 再写入，顺序不能反：写入后再取会把新文档也算成「已存在」。
        # 范围按本次声明的表来取，而不是按本次 sync 字段：某个字段从配置里整个删掉后，
        # 它已经不在 column_infos 里，只有按表前缀才能找到它的历史文档。
        table_ids = [table.name for table in tables]
        existing_ids = await self.value_es_repository.fetch_ids_by_table_ids(table_ids)
        await self.value_es_repository.index(value_infos)

        expected_ids = {value_info.id for value_info in value_infos}
        stale_ids = [doc_id for doc_id in existing_ids if doc_id not in expected_ids]
        if stale_ids:
            await self.value_es_repository.delete_by_ids(stale_ids)
            logger.info(f"ES 清理失效字段取值 {len(stale_ids)} 个")

        return {"indexed": len(value_infos), "deleted": len(stale_ids)}

    async def _save_metrics_to_meta_db(
        self, meta_config: MetaConfig, column_infos: list[ColumnInfo]
    ) -> list[MetricInfo]:
        """把配置里的指标信息和字段依赖关系写入 Meta MySQL"""
        metrics = meta_config.metrics or []
        # 校验必须在写入之前：脏配置一旦入库，运行期只会表现为「答案不对劲」，
        # 排查成本远高于构建期直接终止
        validate_metrics(metrics, column_infos)

        metric_infos: list[MetricInfo] = []
        column_metrics: list[ColumnMetric] = []

        for metric in metrics:
            # MetricInfo 表达指标本身，当前直接用指标名作为稳定业务 id
            metric_info = MetricInfo(
                id=metric.name,
                name=metric.name,
                description=metric.description,
                relevant_columns=metric.relevant_columns,
                alias=metric.alias,
                domain=metric.domain.strip(),
                type=metric.type,
                expr=metric.expr,
                filters=metric.filters,
            )
            metric_infos.append(metric_info)
            for column in metric.relevant_columns:
                # ColumnMetric 单独表达“某个指标依赖某个字段”这层关系
                column_metric = ColumnMetric(column_id=column, metric_id=metric.name)
                column_metrics.append(column_metric)

        # 依赖关系是整体替换语义：同一个指标下不再出现在配置里的字段要删掉。
        # 先读后写：读操作会隐式开启事务，写操作沿用同一笔事务最后一起提交。
        metric_ids = [metric_info.id for metric_info in metric_infos]
        expected_pairs = {
            (column_metric.column_id, column_metric.metric_id)
            for column_metric in column_metrics
        }
        existing_pairs = (
            await self.meta_mysql_repository.get_column_metrics_by_metric_ids(
                metric_ids
            )
        )

        # 指标本身和字段关系要放在同一笔事务里，避免只写入其中一部分
        await self.meta_mysql_repository.save_metric_infos(metric_infos)
        await self.meta_mysql_repository.save_column_metrics(column_metrics)

        stale_pairs = [
            (pair.column_id, pair.metric_id)
            for pair in existing_pairs
            if (pair.column_id, pair.metric_id) not in expected_pairs
        ]
        if stale_pairs:
            await self.meta_mysql_repository.delete_column_metrics(stale_pairs)
            logger.info(f"MySQL 清理失效指标字段关系 {len(stale_pairs)} 条")

        await self.meta_mysql_repository.session.commit()
        return metric_infos

    async def _save_metrics_to_qdrant(
        self, metric_infos: list[MetricInfo], ensure_mode: BuildMode = "check"
    ):
        """把指标元数据推进成向量点，并清理配置里已经删除的点"""
        await self.metric_qdrant_repository.ensure_collection(
            await self._embedding_size(), mode=ensure_mode
        )

        points: list[dict] = []
        for metric_info in metric_infos:
            payload = asdict(metric_info)
            points.extend(
                self._build_points(
                    metric_info.id,
                    payload,
                    self._metric_point_items(metric_info),
                    current_model_slug(),
                )
            )

        stats = await self._sync_points(
            self.metric_qdrant_repository, points, "指标向量"
        )

        # 删除检测：限定在本次声明的指标范围内
        metric_ids = [metric_info.id for metric_info in metric_infos]
        existing = await self.metric_qdrant_repository.fetch_scope_payloads(metric_ids)
        expected_ids = {point["id"] for point in points}
        stale_ids = [point_id for point_id in existing if point_id not in expected_ids]
        if stale_ids:
            await self.metric_qdrant_repository.delete_by_ids(stale_ids)
            logger.info(f"Qdrant 清理失效指标向量点 {len(stale_ids)} 个")

        actual = await self.metric_qdrant_repository.count_by_metric_ids(metric_ids)
        if actual != len(expected_ids):
            logger.warning(
                f"指标向量点数与预期不一致：预期 {len(expected_ids)}，实际 {actual}"
            )
        stats["deleted"] = len(stale_ids)
        return stats

    async def _prune_removed_entities(self, meta_config: MetaConfig):
        """全量对账：删除库里存在但本次配置完全没有声明的表、指标及其下游数据

        只在 --prune 模式下执行。默认不删，避免拿一份只含部分表的配置去跑时
        把其它配置构建进来的数据全部清掉。
        """
        declared_tables = {table.name for table in (meta_config.tables or [])}
        db_tables = set(await self.meta_mysql_repository.get_all_table_ids())
        removed_tables = sorted(db_tables - declared_tables)
        if removed_tables:
            removed_columns = (
                await self.meta_mysql_repository.get_column_ids_by_table_ids(
                    removed_tables
                )
            )
            # 先删下游再删表本身
            await self.meta_mysql_repository.delete_column_infos(removed_columns)
            await self.meta_mysql_repository.delete_table_infos(removed_tables)
            # 表级向量点按表 id 删除，字段向量点按 table_id 删除
            stale_table_points = (
                await self.table_qdrant_repository.fetch_scope_payloads(removed_tables)
            )
            if stale_table_points:
                await self.table_qdrant_repository.delete_by_ids(
                    list(stale_table_points)
                )
            existing = await self.column_qdrant_repository.fetch_scope_payloads(
                removed_tables
            )
            if existing:
                await self.column_qdrant_repository.delete_by_ids(list(existing))
            if removed_columns:
                stale_docs = await self.value_es_repository.fetch_ids_by_column_ids(
                    removed_columns
                )
                if stale_docs:
                    await self.value_es_repository.delete_by_ids(stale_docs)
            logger.info(
                f"prune：移除表 {len(removed_tables)} 张，字段 {len(removed_columns)} 个"
            )

        declared_metrics = {metric.name for metric in (meta_config.metrics or [])}
        db_metrics = set(await self.meta_mysql_repository.get_all_metric_ids())
        removed_metrics = sorted(db_metrics - declared_metrics)
        if removed_metrics:
            await self.meta_mysql_repository.delete_metric_infos(removed_metrics)
            existing = await self.metric_qdrant_repository.fetch_scope_payloads(
                removed_metrics
            )
            if existing:
                await self.metric_qdrant_repository.delete_by_ids(list(existing))
            logger.info(f"prune：移除指标 {len(removed_metrics)} 个")

    async def build(
        self,
        config_path: Path,
        force: bool = False,
        prune: bool = False,
        rebuild: bool = False,
    ):
        """读取配置并依次构建 Meta MySQL Qdrant 和 ES 中的元数据索引

        force 为 True 时忽略配置哈希直接重建；
        prune 为 True 时额外删除库里存在但本次配置没有声明的表和指标；
        rebuild 为 True 时先删掉 Qdrant 集合和 ES 索引再重建，
        用于同名集合整批重算这类「存量数据全部作废」的场景。
        换 Embedding 模型不需要 rebuild：集合名带模型短名，会自动落到新集合。
        """
        ensure_mode: BuildMode = "rebuild" if rebuild else "check"
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        state_key = str(config_path)

        if not force:
            state = await self.meta_mysql_repository.get_build_state(state_key)
            if state and state.config_hash == config_hash:
                logger.info(
                    f"配置文件内容未变化（hash={config_hash[:12]}），跳过本次构建。"
                    "需要强制重建请加 --force"
                )
                return

        context = OmegaConf.load(config_path)
        schema = OmegaConf.structured(MetaConfig)
        meta_config = cast(
            MetaConfig, OmegaConf.to_object(OmegaConf.merge(schema, context))
        )

        try:
            self._validate_domains(meta_config)
            self._validate_priorities(meta_config)
            # 本次构建产生的字段信息。配置只写 metrics 不写 tables 时，
            # 这个列表会保持为空，后面从库里加载已有字段供指标校验使用。
            column_infos: list[ColumnInfo] = []

            # 根据配置文件判断后续要进入哪条构建链路
            if meta_config.tables:
                # 将表信息和字段信息保存到 Meta MySQL
                table_infos, column_infos = await self._save_tables_to_meta_db(
                    meta_config
                )
                await self._prune_column_infos(meta_config, column_infos)
                logger.info("保存表信息和字段信息到 Meta MySQL")
                # 对表信息建立向量索引，作为字段召回前的路线由
                await self._save_table_info_to_qdrant(
                    meta_config, table_infos, ensure_mode=ensure_mode
                )
                logger.info("为表信息建立向量索引")
                # 对字段信息建立向量索引
                await self._save_column_info_to_qdrant(
                    meta_config, column_infos, ensure_mode=ensure_mode
                )
                logger.info("为字段信息建立向量索引")
                # 对指定的维度字段取值建立全文索引
                await self._save_value_info_to_es(
                    meta_config, column_infos, ensure_mode=ensure_mode
                )
                logger.info("为字段取值建立全文索引")

            # 根据配置文件同步指定的指标信息
            if meta_config.metrics:
                # 只更新指标时，校验依据要从库里取已有字段。
                # 不能用空列表，否则所有 relevant_columns 都会被判为不存在。
                validation_columns = column_infos
                if not validation_columns:
                    validation_columns = (
                        await self.meta_mysql_repository.get_all_column_infos()
                    )
                    logger.info(
                        f"本次未声明表，指标校验使用库中已有字段 {len(validation_columns)} 个"
                    )

                # 将指标信息和字段依赖关系保存到 Meta MySQL
                metric_infos = await self._save_metrics_to_meta_db(
                    meta_config, validation_columns
                )
                logger.info("保存指标信息到数据库成功")

                # 对指标信息建立向量索引
                await self._save_metrics_to_qdrant(
                    metric_infos, ensure_mode=ensure_mode
                )
                logger.info("为指标信息建立向量索引成功")

            if prune:
                await self._prune_removed_entities(meta_config)
        except Exception:
            # 失败也要落库，否则下次重跑会以为配置没变而过早跳过。
            # 这里用 commit() 而不是 begin()：前面的读操作已经在 Session 上隐式开过事务，
            # 再显式 begin() 会抛 A transaction is already begun。
            await self.meta_mysql_repository.save_build_state(
                state_key, config_hash, datetime.now(), "FAILED"
            )
            await self.meta_mysql_repository.session.commit()
            raise

        await self.meta_mysql_repository.save_build_state(
            state_key, config_hash, datetime.now(), "SUCCESS"
        )
        await self.meta_mysql_repository.session.commit()
        logger.info(f"构建完成，配置 hash={config_hash[:12]}")
