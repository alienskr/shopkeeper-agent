"""
指标向量仓储

管理指标向量集合，并把 Service 层准备好的指标 point 批量写入 Qdrant

字段和指标虽然都用向量检索，但它们是两类不同对象
所以指标单独使用 metric_info_collection，避免后续召回时和字段结果混在一起

重跑构建时同样需要按 id 取回 payload / 向量、按差集删除，
逻辑和字段仓储一致，只是过滤字段不同。
"""

from typing import Literal, cast
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.log import logger
from app.core.model_identity import build_collection_name, current_model_slug
from app.core.point_payload import PAYLOAD_EMBEDDING_MODEL, strip_payload_meta
from app.entities.metric_info import MetricInfo

EnsureMode = Literal["check", "merge", "rebuild", "verify"]


class MetricQdrantRepository:
    """负责指标向量集合的创建 写入和基础检索"""

    base_collection_name = "metric_info_collection"
    # 指标侧删除检测按指标 id 过滤；模型标记用于启动校验；
    # domain 供后续按业务域过滤候选指标
    payload_indexes = {
        "id": models.PayloadSchemaType.KEYWORD,
        PAYLOAD_EMBEDDING_MODEL: models.PayloadSchemaType.KEYWORD,
        "domain": models.PayloadSchemaType.KEYWORD,
    }

    def __init__(self, client: AsyncQdrantClient):
        self.client = client
        self.collection_name = build_collection_name(self.base_collection_name)

    async def ensure_collection(self, size: int, mode: EnsureMode = "check"):
        """确保指标向量集合存在，并校验它和代码声明一致

        mode 语义和字段集合一致，见 column_qdrant_repository 的说明。
        """
        exists = await self.client.collection_exists(self.collection_name)

        if exists and mode == "rebuild":
            logger.warning(f"重建指标向量集合：{self.collection_name}")
            await self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            if mode == "verify":
                raise RuntimeError(
                    f"集合 {self.collection_name} 不存在。"
                    f"当前 Embedding 模型短名是 {current_model_slug()}，"
                    "说明知识库还没按这个模型构建过。"
                    "先运行 build_meta_knowledge 构建再启动服务。"
                )
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    # 向量维度和模型实际输出一致，由调用方探测后传入
                    size=size,
                    distance=Distance.COSINE,
                ),
            )
        elif mode in ("check", "verify"):
            await self._verify_collection(size)

        for field_name, field_schema in self.payload_indexes.items():
            await self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    async def _verify_collection(self, expected_size: int):
        """校验现有集合的向量维度和 payload 索引是否与当前模型一致"""
        info = await self.client.get_collection(self.collection_name)
        vectors_config = info.config.params.vectors
        # 单向量集合返回 VectorParams；命名向量集合返回 dict，None 表示没声明
        if not isinstance(vectors_config, VectorParams):
            raise RuntimeError(
                f"集合 {self.collection_name} 不是单向量结构，无法校验维度。"
                f"实际类型：{type(vectors_config).__name__}，需要重建集合。"
            )
        actual_size = vectors_config.size
        if actual_size != expected_size:
            raise RuntimeError(
                f"集合 {self.collection_name} 的向量维度是 {actual_size}，"
                f"当前 Embedding 模型输出 {expected_size} 维。"
                "集合是别的模型建的，需要用 mode='rebuild' 重建，"
                "或者把模型换回构建集合时用的那个。"
            )

        existing_indexes = set((info.payload_schema or {}).keys())
        missing_indexes = set(self.payload_indexes) - existing_indexes
        if missing_indexes:
            raise RuntimeError(
                f"集合 {self.collection_name} 缺少 payload 索引：{sorted(missing_indexes)}。"
                "需要用 mode='merge' 补齐或 mode='rebuild' 重建。"
            )

    async def count_stale_model(self, model: str) -> int:
        """统计不属于当前模型产出的点，语义同字段仓储"""
        result = await self.client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must_not=[
                    models.FieldCondition(
                        key=PAYLOAD_EMBEDDING_MODEL,
                        match=models.MatchValue(value=model),
                    )
                ]
            ),
            exact=True,
        )
        return result.count

    async def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        payloads: list[dict],
        batch_size: int = 10,
    ):
        """分批 upsert 指标向量点，避免一次提交过多 point"""
        # ids embeddings payloads 三个列表按相同下标组成一条完整的 Qdrant point
        points: list[PointStruct] = [
            PointStruct(id=id, vector=embedding, payload=payload)
            for id, embedding, payload in zip(ids, embeddings, payloads)
        ]
        for i in range(0, len(points), batch_size):
            await self.client.upsert(
                collection_name=self.collection_name, points=points[i : i + batch_size]
            )

    async def fetch_payloads(self, ids: list[str], batch_size: int = 256) -> dict:
        """按 id 取回已有 payload，用于判断点是否已存在以及内容是否变化"""
        payloads: dict[str, dict] = {}
        for i in range(0, len(ids), batch_size):
            records = await self.client.retrieve(
                collection_name=self.collection_name,
                ids=ids[i : i + batch_size],
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                if record.payload is not None:
                    payloads[str(record.id)] = record.payload
        return payloads

    async def fetch_vectors(self, ids: list[str], batch_size: int = 64) -> dict:
        """按 id 取回已有向量，供文本没变但 payload 需要更新的点复用"""
        vectors: dict[str, list[float]] = {}
        for i in range(0, len(ids), batch_size):
            records = await self.client.retrieve(
                collection_name=self.collection_name,
                ids=ids[i : i + batch_size],
                with_payload=False,
                with_vectors=True,
            )
            for record in records:
                # with_vectors=True 时 vector 一定存在，类型标注覆盖了关闭时的 None
                vectors[str(record.id)] = cast(list[float], record.vector)
        return vectors

    async def fetch_scope_payloads(self, metric_ids: list[str]) -> dict:
        """取回本次配置声明过的指标范围内所有点的 payload

        删除检测限定在声明的指标范围内，不碰其它配置构建进来的数据。
        """
        if not metric_ids:
            return {}

        payloads: dict[str, dict] = {}
        offset = None
        while True:
            records, offset = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="id", match=models.MatchAny(any=metric_ids)
                        )
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                if record.payload is not None:
                    payloads[str(record.id)] = record.payload
            if offset is None:
                break
        return payloads

    async def count_by_metric_ids(self, metric_ids: list[str]) -> int:
        """统计指定指标范围内实际有多少个点，用于构建后核对"""
        if not metric_ids:
            return 0
        result = await self.client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="id", match=models.MatchAny(any=metric_ids)
                    )
                ]
            ),
            exact=True,
        )
        return result.count

    async def delete_by_ids(self, ids: list[str], batch_size: int = 256):
        """按 id 批量删除点，用于清理配置里已经移除的指标别名和指标本身"""
        for i in range(0, len(ids), batch_size):
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=cast(list[int | str | UUID], ids[i : i + batch_size])
                ),
            )

    async def search(
        self,
        embedding: list[float],
        score_threshold: float,
        limit: int,
        *,
        query_filter: models.Filter | None = None,
    ) -> list[tuple[MetricInfo, float]]:
        """按向量相似度检索指标元数据，返回 (实体, 分数)

        score_threshold 和 limit 不给默认值，由调用方按 conf 传入。
        指标库规模远小于字段库，同样参数下严格程度不同，必须分开配。

        query_filter 按 payload 前置过滤，后续可用于限定指标 id 或业务域。
        传 None 时行为和原来一致。
        """

        result = await self.client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
        )
        # payload 里混有构建元数据字段，构造实体前必须先过滤掉
        return [
            (MetricInfo(**strip_payload_meta(point.payload)), float(point.score))
            for point in result.points
        ]

    async def search_batch(
        self,
        embeddings: list[list[float]],
        score_threshold: float,
        limit: int,
        *,
        query_filter: models.Filter | None = None,
    ) -> list[list[tuple[MetricInfo, float]]]:
        """一次提交多个查询向量，返回和输入顺序一致的分组结果"""
        if not embeddings:
            return []

        requests = [
            models.QueryRequest(
                query=embedding,
                filter=query_filter,
                limit=limit,
                score_threshold=score_threshold,
                # 批量接口不传时默认不返回 payload，还原实体必须显式要求
                with_payload=True,
            )
            for embedding in embeddings
        ]
        responses = await self.client.query_batch_points(
            collection_name=self.collection_name,
            requests=requests,
        )
        return [
            [
                (MetricInfo(**strip_payload_meta(point.payload)), float(point.score))
                for point in response.points
            ]
            for response in responses
        ]
