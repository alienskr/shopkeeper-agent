# 存储层结构契约

这份文档说明同一份业务数据在 MySQL、Qdrant、Elasticsearch 里的表达方式，以及哪种表达是权威源、哪种是派生投影。目的是防止后续维护时做错误的「统一」：给 Qdrant 再加一层 ORM，或者把 SQLAlchemy 模型直接塞进向量 payload。

## 一句话规则

**实体是跨层唯一表达；ORM 只存在于 MySQL 元数据层；Qdrant payload 和 ES `_source` 是实体的序列化投影，可以随时从权威源重建。**

## 三层职责

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 配置 | `conf/meta_config.yaml`、`app/conf/meta_config.py` | 人写的声明，描述要构建哪些表、字段和指标 |
| 实体 | `app/entities/` | 跨 Service / Repository 传递的业务对象，不依赖任何存储客户端 |
| ORM | `app/models/` | 只服务 Meta MySQL 的 SQLAlchemy 模型，不离开 Repository 层 |

Service 层只接收和返回实体。Repository 负责实体与存储结构之间的转换：MySQL 走 Mapper，Qdrant / ES 直接序列化实体。

## 各存储的权威性

| 存储 | 保存的对象 | 结构 | 权威性 |
| --- | --- | --- | --- |
| MySQL `meta` 库 | `TableInfo`、`ColumnInfo`、`MetricInfo`、`ColumnMetric` | `*MySQL` ORM 模型，字段见 `docker/mysql/meta.sql` | **权威源** |
| Qdrant `table_info_collection_<模型短名>` | 表向量及其 payload | `asdict(TableInfo)` + 构建元数据 | 派生索引，可重建 |
| Qdrant `column_info_collection_<模型短名>` | 字段向量及其 payload | `asdict(ColumnInfo)` + 下划线开头的构建元数据 | 派生索引，可重建 |
| Qdrant `metric_info_collection_<模型短名>` | 指标向量及其 payload | `asdict(MetricInfo)` + 构建元数据 | 派生索引，可重建 |
| Elasticsearch `value_index` | 字段真实取值的全文索引 | `asdict(ValueInfo)` 作为 `_source` | 派生索引，可重建 |
| MySQL `dw` 库 | 教学数仓原始数据 | 业务表 | 字段取值的源头 |

`ValueInfo` 没有对应的元数据 ORM：它的源头是 DW 数仓，ES 只是把 `select distinct` 的结果建成可检索的全文索引。

## Qdrant payload

写入时的结构：

```python
payload = asdict(column_info)          # 实体字段
payload = build_payload(               # 附加构建元数据
    payload,
    kind="name",                       # name / desc / alias
    text=embedding_text,
    embedding_model=current_model_slug(),
)
```

构建元数据固定以下划线开头，不属于任何实体：

| 字段 | 用途 |
| --- | --- |
| `_kind` | 这个点由实体的哪一部分生成 |
| `_content_hash` | 向量化文本的 sha256，文本没变就复用旧向量 |
| `_embedding_model` | 产出该向量的模型短名 |

从 payload 还原实体前必须调用 `strip_payload_meta()`。直接把 payload 展开给 `ColumnInfo(**payload)` 会因为这些字段报未知参数。

`domain`（业务域）是 `TableInfo` 和 `MetricInfo` 的实体字段，写入 MySQL 权威源，同时随 `asdict` 进入指标向量点和表向量点的 payload，并在两个集合上建 KEYWORD 索引，供按业务域过滤。`priority`（热点优先级）是 `TableInfo` 的实体字段，写入 MySQL 权威源并随 `asdict` 进入表向量点的 payload，供表级路由做优先级加权。

## ES `_source`

ES 文档就是 `asdict(ValueInfo)`：

```json
{
  "id": "dim_region.region_name.华北",
  "value": "华北",
  "column_id": "dim_region.region_name"
}
```

`id` 同时作为 ES 文档 `_id`，重复构建时覆盖同一条记录。索引 mapping 由 `ValueESRepository.index_mappings` 声明，`dynamic: False` 表示代码没声明的字段会被静默丢弃，所以改结构后必须用 `rebuild` 模式重建索引。`value` 字段索引侧用 `ik_max_word` 覆盖多粒度，查询侧用 `ik_smart` 取粗粒度词，减少短词过度匹配；已有索引的 mapping 不会随代码自动更新，同样需要 `rebuild`。

## Mapper 的边界

- `to_model`：实体 → ORM，逐字段显式映射。实体或 ORM 任一侧增删字段，这里必须同步修改。
- `to_entity`：ORM → 实体，对必填字段做空值兜底（数据库已加 `NOT NULL`，兜底用于旧库和手工数据）。

Mapper 是唯一同时知道实体和 ORM 结构的地方，也是唯一能发现字段漂移的地方。其他层不要绕过 Mapper 直接构造 ORM 模型。

## 重建顺序

权威源和派生索引的更新顺序固定为：

1. 写 Meta MySQL（表、字段、指标、关联关系）
2. 清理配置里已删除的元数据
3. 用 `--rebuild` 重建 Qdrant 集合和 ES 索引
4. 从实体重新生成 payload / `_source`

反过来做（先改索引再改元数据）会在中途留下与权威源不一致的索引内容。

## 不要做的事

- 不要给 Qdrant / ES 增加 ORM 模型。它们没有 schema 迁移需求，实体序列化已经足够。
- 不要把 `ColumnInfoMySQL` 等 ORM 对象直接放进 payload 或 `_source`。ORM 字段名、类型和实体不保证一致，且会把数据库细节泄漏到检索层。
- 不要在 Service 层直接拼 payload 或 `_source`。序列化入口集中在 `build_payload`、`asdict` 和 Repository 内。
- 不要以 Qdrant / ES 的内容为准反向修正 MySQL。派生索引可以重建，权威源不能从投影恢复。
