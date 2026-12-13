"""业务实体包

实体是跨层的唯一业务表达：Service 和 Repository 之间传递的都是这里的
dataclass，不直接暴露 SQLAlchemy 模型。

存储层契约：

- MySQL ``meta`` 库中的 ORM 模型是表、字段、指标和关联关系的权威源
- Qdrant payload 和 ES ``_source`` 是实体的序列化投影，属于派生索引，可重建
- ORM 只在 ``app/models`` 和 Repository 内部存在，不要放进 payload / ``_source``
- 从 payload 还原实体前必须剥离 ``_kind`` / ``_content_hash`` / ``_embedding_model``

完整说明见 ``docs/storage-contract.md``。
"""
