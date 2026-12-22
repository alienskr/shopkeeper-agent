"""
字段取值 ES 仓储

把字段真实取值组织成 Elasticsearch 全文索引，并提供索引创建 批量写入和关键词检索能力

Service 层负责决定哪些字段需要同步
Repository 只关心索引是否存在 ValueInfo 如何写进 ES 以及如何按关键词召回
"""

from dataclasses import asdict
from typing import Any, ClassVar, Literal

from elasticsearch import ApiError, AsyncElasticsearch, ConnectionTimeout
from elasticsearch import ConnectionError as ESConnectionError

from app.core.circuit_breaker import es_breaker
from app.core.log import logger
from app.entities.value_info import ValueInfo

EnsureMode = Literal["check", "merge", "rebuild"]


def _is_unhealthy(exc: Exception) -> bool:
    """判断异常是否说明 ES 本身不可用

    只有连接层错误和临时性状态码才算依赖故障。404（索引不存在）、400
    （查询写错）说明服务是活的，不能计入熔断，否则故障恢复后请求遇到一个
    业务错误，熔断又会被重新打开。
    """
    if isinstance(exc, (ESConnectionError, ConnectionTimeout)):
        return True
    if isinstance(exc, ApiError):
        return exc.status_code in {429, 500, 502, 503, 504}
    return False


class ValueESRepository:
    """负责字段取值全文索引的创建 写入和基础检索"""

    # value 字段使用 IK 分词，这样地区 会员等级 品类等中文值才能按全文方式检索。
    # 不单独声明 search_analyzer 时 ES 会沿用 analyzer，写入和查询两侧都是 ik_max_word。
    # 第 13 项如果要把查询侧改成 ik_smart，必须在这里显式加上 search_analyzer，
    # 并且用 mode="rebuild" 重建索引 —— 已有的 mapping 不会因为改代码而生效。
    index_mappings: ClassVar[dict[str, Any]] = {
        "dynamic": False,
        "properties": {
            "id": {"type": "keyword"},
            "value": {
                "type": "text",
                "analyzer": "ik_max_word",
            },
            "column_id": {"type": "keyword"},
        },
    }

    def __init__(self, client: AsyncElasticsearch, index_name: str):
        self.client = client
        # 索引名由调用方从 app_config.es.index_name 传入，不在代码里硬编码。
        # 保留构造参数而不是在仓储里读全局配置：评测和测试可以注入别的索引名
        self.index_name = index_name

    async def ensure_index(self, mode: EnsureMode = "check"):
        """确保字段取值索引存在，并校验它和代码声明一致

        原来的实现是「存在就 return」，mapping 变更永不生效。
        index_mappings 里写了 dynamic: False，所以新字段会被静默丢弃 ——
        代码加了字段、索引没重建，写入的数据直接消失，不报任何错。

        mode 的三种取值：
        - check：默认。索引存在就比对 mapping，不一致直接抛错
        - merge：跳过校验，只保证索引存在
        - rebuild：删掉索引重建，用于分词策略变更或 mapping 结构调整
        """
        # indices.exists 返回 HeadApiResponse，布尔语义明确后再参与赋值
        exists = bool(await self.client.indices.exists(index=self.index_name))

        if exists and mode == "rebuild":
            logger.warning(f"重建字段取值索引：{self.index_name}")
            await self.client.indices.delete(index=self.index_name)
            exists = False

        if not exists:
            await self.client.indices.create(
                index=self.index_name, mappings=self.index_mappings
            )
            return

        if mode == "check":
            await self._verify_index()

    async def _verify_index(self):
        """校验现有索引的 mapping 是否和代码声明一致

        只比对 properties 里的字段定义，不比对 ES 自带的元信息。

        比对的语义是「代码声明的每个键都必须匹配」：
        - 代码声明了但 ES 没有 → 报错（dynamic: False 会静默丢弃写入）
        - 两边都有但值不同 → 报错（分词策略变了不会报错，只会悄悄影响召回）
        - ES 有但代码没声明 → 忽略，避免因为 ES 默认补全的字段产生误报
        """
        resp = await self.client.indices.get_mapping(index=self.index_name)
        actual = resp[self.index_name]["mappings"]

        expected_properties = self.index_mappings["properties"]
        actual_properties = actual.get("properties", {})

        missing = set(expected_properties) - set(actual_properties)
        if missing:
            raise RuntimeError(
                f"索引 {self.index_name} 缺少字段：{sorted(missing)}。"
                "dynamic: False 会静默丢弃这些字段的写入，"
                "需要用 mode='rebuild' 重建索引。"
            )

        # 逐字段比对代码声明过的键。ES 里多出来的键不参与比对。
        mismatched = []
        for field_name, expected in expected_properties.items():
            actual_field = actual_properties.get(field_name, {})
            for key, value in expected.items():
                if actual_field.get(key) != value:
                    mismatched.append(
                        f"{field_name}.{key}: ES={actual_field.get(key)!r} 代码={value!r}"
                    )

        if mismatched:
            raise RuntimeError(
                f"索引 {self.index_name} 的 mapping 与代码声明不一致："
                f"{mismatched}。需要用 mode='rebuild' 重建索引。"
            )

    async def index(self, value_infos: list[ValueInfo], batch_size=20):
        """分批写入字段取值，避免一次 bulk 过大"""
        if not value_infos:
            return

        for i in range(0, len(value_infos), batch_size):
            batch_value_infos = value_infos[i : i + batch_size]
            batch_operations = []
            for value_info in batch_value_infos:
                # 用 ValueInfo.id 作为文档 id，这样重复构建时会覆盖同一条值记录
                batch_operations.append(
                    {"index": {"_index": self.index_name, "_id": value_info.id}}
                )
                batch_operations.append(asdict(value_info))
            await self.client.bulk(operations=batch_operations)

    async def fetch_ids_by_column_ids(self, column_ids: list[str]) -> list[str]:
        """取回指定字段下已有的全部文档 id，用于算出哪些取值已经被删掉

        只取 _id 不取 _source：删除检测只需要 id 集合，取正文是浪费带宽。
        ES 不允许对 _id 做排序（fielddata 默认关闭），所以用 scroll 而不是 search_after。
        """
        if not column_ids:
            return []

        return await self._scroll_ids({"terms": {"column_id": list(column_ids)}})

    async def fetch_ids_by_table_ids(self, table_ids: list[str]) -> list[str]:
        """取回指定表范围内所有已有文档 id

        column_id 的格式是 `表名.字段名`，用 prefix 匹配表名，
        这样即使某个字段已经从配置里删掉，它的历史文档也能被找出来。
        """
        if not table_ids:
            return []

        return await self._scroll_ids(
            {
                "bool": {
                    "should": [
                        {"prefix": {"column_id": f"{table_id}."}}
                        for table_id in table_ids
                    ],
                    "minimum_should_match": 1,
                }
            }
        )

    async def _scroll_ids(self, query: dict) -> list[str]:
        """用 scroll 遍历所有命中文档，只返回 _id"""
        resp = await self.client.search(
            index=self.index_name,
            query=query,
            # 只取 _id，不取 _source。ES 8 客户端对应参数名是 source
            source=False,
            size=1000,
            scroll="1m",
        )
        scroll_id = resp["_scroll_id"]
        ids = [hit["_id"] for hit in resp["hits"]["hits"]]
        try:
            while len(resp["hits"]["hits"]) == 1000:
                resp = await self.client.scroll(scroll_id=scroll_id, scroll="1m")
                ids.extend(hit["_id"] for hit in resp["hits"]["hits"])
        finally:
            await self.client.clear_scroll(scroll_id=scroll_id)
        return ids

    async def delete_by_ids(self, ids: list[str], batch_size: int = 500):
        """按文档 id 批量删除，用于清理配置里已经移除的字段取值"""
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            operations = [
                {"delete": {"_index": self.index_name, "_id": doc_id}}
                for doc_id in batch_ids
            ]
            await self.client.bulk(operations=operations)

    async def search(
        self,
        keyword: str,
        relative_threshold: float,
        limit: int,
        *,
        column_ids: list[str] | None = None,
    ) -> list[tuple[ValueInfo, float]]:
        """按关键词全文检索字段取值，返回 (实体, BM25 分数)

        relative_threshold 和 limit 不给默认值，由调用方按 conf 传入。
        ES 这里的分数是 BM25，和 Qdrant 的余弦相似度不是一个量纲，而且
        没有固定上下界：同一个绝对阈值在索引很小时可能全量命中，语料涨上来
        后又会误杀高频词。所以这里不用 min_score，改为取回 top limit 后
        保留 score >= relative_threshold × top_score 的命中。

        column_ids 非空时只在指定字段的取值里检索，减少无关字段的取值噪声；
        为 None 或空列表时保持全索引检索。

        熔断打开时直接抛 CircuitOpenError，不发起请求。ES 挂掉时每个关键词
        都去重试一遍，会把恢复窗口挤掉。
        """

        match_query: dict[str, Any] = {"match": {"value": keyword}}
        query: dict[str, Any] = match_query
        if column_ids:
            query = {
                "bool": {
                    "must": [match_query],
                    "filter": [{"terms": {"column_id": list(column_ids)}}],
                }
            }

        es_breaker.guard()
        try:
            resp = await self.client.search(
                index=self.index_name,
                # value 字段启用了 IK 分词，match 查询可以处理中文短语和枚举值匹配
                query=query,
                size=limit,
            )
        except Exception as exc:
            if _is_unhealthy(exc):
                es_breaker.record_failure()
            else:
                es_breaker.record_success()
            raise
        es_breaker.record_success()

        hits = resp["hits"]["hits"]
        if not hits:
            return []
        # ES 按 _score 降序返回，第一条就是本次查询的最高分
        top_score = float(hits[0]["_score"])
        cutoff = top_score * relative_threshold
        # ES 文档 _source 中保存的是 ValueInfo 的字段结构；分数单独作为元组返回，
        # 不写进实体，避免后续 asdict 序列化时进入 _source
        return [
            (ValueInfo(**hit["_source"]), float(hit["_score"]))
            for hit in hits
            if float(hit["_score"]) >= cutoff
        ]
