"""
字段向量仓储

管理字段向量集合并把已经准备好的 point 批量写入 Qdrant

Service 层负责决定一个字段要拆成哪些 point 以及哪些点需要重算向量
Repository 只关心集合存在 向量点如何稳定落库 以及如何按 id 取回或删除

重跑构建时这里提供三样能力：
- 按 id 批量取回已有 payload，供 Service 判断哪些点不用重新 embedding
- 按 id 批量取回已有向量，供文本没变的点复用
- 按 id 差集删除，清理配置里已经删掉的别名和字段
"""

from typing import Literal, cast
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PointStruct
from qdrant_client.models import Distance, VectorParams

from app.core.log import logger
from app.core.model_identity import build_collection_name, current_model_slug
from app.core.point_payload import PAYLOAD_EMBEDDING_MODEL, strip_payload_meta
from app.entities.column_info import ColumnInfo

# check: 校验现有集合和代码声明是否一致，不一致直接报错；集合不存在就创建
# merge: 跳过一致性校验，只补齐缺失的集合和索引
# rebuild: 删掉集合重建，用于换 Embedding 模型或改了向量维度
# verify: 只校验不创建。带这个模式建集合会直接报错，用于服务启动时
#         确认知识库已经构建过，而不是悄悄建一个空集合让召回全是空结果
EnsureMode = Literal["check", "merge", "rebuild", "verify"]


class ColumnQdrantRepository:
    """负责字段向量集合的创建 写入和基础检索"""

    base_collection_name = "column_info_collection"
    # 删除检测需要按表范围过滤，召回路由也需要按表过滤，两个字段都建索引。
    # 模型标记也建索引：启动校验要按它排查别的模型算出来的点
    payload_indexes = {
        "table_id": models.PayloadSchemaType.KEYWORD,
        "id": models.PayloadSchemaType.KEYWORD,
        # 主外键召回需要按 role 过滤。没有索引也能过滤，但会在 payload 上
        # 做更多扫描；索引在 ensure_collection 时幂等补齐
        "role": models.PayloadSchemaType.KEYWORD,
        PAYLOAD_EMBEDDING_MODEL: models.PayloadSchemaType.KEYWORD,
    }

    def __init__(self, client: AsyncQdrantClient):
        self.client = client
        # 集合名带模型短名：换模型即换集合，旧向量不会和新查询混在一起
        self.collection_name = build_collection_name(self.base_collection_name)

    async def ensure_collection(self, size: int, mode: EnsureMode = "check"):
        """确保字段向量集合存在，并校验它和代码声明一致

        原来的实现是「存在就 return」，四种问题永远发现不了：
        - 改了 payload 索引或向量维度，代码更新后集合还是旧的
        - 半成品集合（建了一半、写了一半）被当成成品继续用
        - 换 Embedding 模型后旧向量在新查询下是噪声
        - 维度不匹配要到第一次写入或查询时才会炸

        size 是调用方探测到的模型实际输出维度。不能从配置读：配置是手写的，
        和容器里真正加载的模型没有绑定关系，写错了没有任何报错路径能发现。

        mode 的四种取值：
        - check：默认。集合存在就校验维度和 payload 索引，不存在就创建
        - merge：跳过校验，只补齐缺失的集合和索引，用于已知不一致但要先跑通
        - rebuild：删掉集合重建，用于换模型或改维度
        - verify：集合不存在直接报错，存在则校验。服务启动用这个模式
        """
        exists = await self.client.collection_exists(self.collection_name)

        if exists and mode == "rebuild":
            logger.warning(f"重建字段向量集合：{self.collection_name}")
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
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )
        elif mode in ("check", "verify"):
            await self._verify_collection(size)

        # 索引创建是幂等的，重复执行只是覆盖相同声明
        for field_name, field_schema in self.payload_indexes.items():
            await self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    async def _verify_collection(self, expected_size: int):
        """校验现有集合的向量维度和 payload 索引是否与当前模型一致

        维度不一致必须报错：换 Embedding 模型后旧向量和新查询向量不在同一个空间，
        混在一起检索出来的是噪声，而且不会报任何错，只会答错。
        """
        info = await self.client.get_collection(self.collection_name)
        vectors_config = info.config.params.vectors
        # 单向量集合返回 VectorParams；命名向量集合返回 dict，None 表示没声明。
        # 这个仓储只创建单向量集合，另外两种说明集合是别处按不同结构建的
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
                "删除检测和按表过滤会因此退化成全量扫描，"
                "需要用 mode='merge' 补齐或 mode='rebuild' 重建。"
            )

    async def count_stale_model(self, model: str) -> int:
        """统计不属于当前模型产出的点

        集合名已经带模型短名，这里再查一遍是防异常路径：手工复制集合、
        从备份恢复、回滚时改错名字，都会让集合名和内容对不上。
        没有这个字段的老点也算在内 —— 它们的来源无法确认。
        """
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
        """分批 upsert 字段向量点，避免一次提交过多 point"""
        points: list[PointStruct] = [
            PointStruct(id=id, vector=embedding, payload=payload)
            for id, embedding, payload in zip(ids, embeddings, payloads)
        ]
        for i in range(0, len(points), batch_size):
            await self.client.upsert(
                collection_name=self.collection_name, points=points[i : i + batch_size]
            )

    async def fetch_payloads(self, ids: list[str], batch_size: int = 256) -> dict:
        """按 id 取回已有 payload，用于判断点是否已存在以及内容是否变化

        只取 payload 不取向量：大部分点只需要比对哈希，传向量是浪费。
        """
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

    async def fetch_scope_payloads(self, table_ids: list[str]) -> dict:
        """取回本次配置声明过的表范围内所有点的 payload

        删除检测必须限定在声明的表范围内，否则拿一份只含三张表的配置去跑，
        会把其它配置构建进来的数据全部当成垃圾删掉。
        """
        if not table_ids:
            return {}

        payloads: dict[str, dict] = {}
        offset = None
        while True:
            records, offset = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="table_id", match=models.MatchAny(any=table_ids)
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

    async def count_by_table_ids(self, table_ids: list[str]) -> int:
        """统计指定表范围内实际有多少个点，用于构建后核对"""
        if not table_ids:
            return 0
        result = await self.client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="table_id", match=models.MatchAny(any=table_ids)
                    )
                ]
            ),
            exact=True,
        )
        return result.count

    async def delete_by_ids(self, ids: list[str], batch_size: int = 256):
        """按 id 批量删除点，用于清理配置里已经移除的别名和字段"""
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
    ) -> list[tuple[ColumnInfo, float]]:
        """按向量相似度检索字段元数据，返回 (实体, 分数) 并按语义保留分数

        score_threshold 和 limit 不给默认值：选多少是调用方的决定，
        仓储只负责按给定参数查。参数放在 conf/app_config.yaml 的 recall 段，
        节点传进来，这样扫阈值不用改代码。

        query_filter 按 payload 做前置过滤，例如限定 table_id 或 role。
        过滤必须交给 Qdrant 在算 top-k 之前完成：如果先取全库 top-k 再在
        Python 里筛，无关点会占掉 limit 名额，过滤后条数不足且漏掉目标范围
        里本应召回的字段。传 None 时行为和原来一致。

        返回值带分数：调用方需要排序、截断和日志分析都依赖它。
        分数不写进实体，避免 asdict 序列化时混进 payload。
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
            (ColumnInfo(**strip_payload_meta(point.payload)), float(point.score))
            for point in result.points
        ]

    async def search_batch(
        self,
        embeddings: list[list[float]],
        score_threshold: float,
        limit: int,
        *,
        query_filter: models.Filter | None = None,
    ) -> list[list[tuple[ColumnInfo, float]]]:
        """一次提交多个查询向量，返回和输入顺序一致的分组结果

        第 19 项：关键词通常有 10-15 个，逐个 query_points 会产生同样数量的
        网络往返。query_batch_points 把所有向量放进一次请求，Qdrant 内部按
        单次查询的语义分别返回 top-k，每条查询的过滤和阈值规则不变。
        """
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
                (ColumnInfo(**strip_payload_meta(point.payload)), float(point.score))
                for point in response.points
            ]
            for response in responses
        ]
