"""
应用主配置

定义 conf/app_config.yaml 在程序中的结构化配置对象
项目启动后会在这里一次性完成配置文件加载和类型化转换，其他模块只需要导入 app_config
就可以按属性方式读取日志 MySQL Qdrant Embedding Elasticsearch 和 LLM 配置
"""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from dotenv import load_dotenv
from omegaconf import OmegaConf


@dataclass
class File:
    """文件日志配置"""

    enable: bool
    level: str
    path: str
    rotation: str
    retention: str


@dataclass
class Console:
    """控制台日志配置"""

    enable: bool
    level: str


@dataclass
class LoggingConfig:
    """日志总配置"""

    file: File
    console: Console


@dataclass
class DBConfig:
    """MySQL 连接配置"""

    host: str
    port: int
    user: str
    password: str
    database: str


@dataclass
class QdrantConfig:
    """Qdrant 连接配置

    向量维度不在这里：它是 Embedding 模型输出的属性，由
    model_identity.probe_dimension 在构建和启动时探测。
    """

    host: str
    port: int
    # 单次请求超时。重试预算按「超时 × 尝试次数 + 退避」倒推，
    # 三路召回并行，总延迟取最大值，必须控制在几秒内
    timeout: float


@dataclass
class EmbeddingConfig:
    """Embedding 服务配置

    startup_timeout 和应用侧等待就绪的上限、docker-compose 的 healthcheck
    start_period 用同一个环境变量，避免「应用等 30 秒、容器说自己 120 秒才好」
    这种两边各拍一个数字的情况。
    """

    host: str
    port: int
    model: str
    startup_timeout: float


@dataclass
class ESConfig:
    """Elasticsearch 配置

    request_timeout 和 max_retries 一起决定一次检索的最坏耗时。
    默认 10 秒 × 3 次重试对请求级预算来说太长，必须压到秒级。
    """

    host: str
    port: int
    index_name: str
    request_timeout: float
    max_retries: int


@dataclass
class RerankerConfig:
    """TEI reranker 服务配置

    cross-encoder 服务是可选依赖：不可用时 rerank 节点跳过重排，
    沿用向量召回分数顺序，不影响问数链路
    """

    host: str
    port: int
    # 单次 /rerank 请求超时。max_attempts 次尝试加退避必须落在 rerank 阶段预算内
    timeout: float
    max_attempts: int


@dataclass
class LLMConfig:
    """大模型调用配置

    采样参数分两档：SQL 生成、过滤这类节点要稳定，用 temperature；
    关键词扩展要多样性，用 diverse_temperature。
    max_retries 限制 SDK 内部重试次数，避免和请求级预算冲突。
    """

    model_name: str
    api_key: str
    base_url: str
    temperature: float
    diverse_temperature: float
    max_retries: int


@dataclass
class RequestBudgetConfig:
    """一次请求的时间预算，单位秒

    阶段预算之和不超过 total：召回 10 + 重排 4 + 过滤 8 + SQL 12 = 34。
    数值来自对阶段耗时的观测，改了模型或检索参数后要重新看日志。
    """

    total: float
    recall: float
    rerank: float
    filter: float
    sql: float

    def stage_budgets(self) -> dict[str, float]:
        return {
            "recall": self.recall,
            "rerank": self.rerank,
            "filter": self.filter,
            "sql": self.sql,
        }


@dataclass
class RecallChannelConfig:
    """单路召回的检索参数

    score_threshold 和 limit 原来写死在仓储方法签名默认值里。
    放在那里有三个问题：
    - 选多少是调用方的决定，仓储只负责「拿这个向量和这个阈值去查」
    - 三路召回共用同一个 0.6，但 Qdrant 的余弦相似度和 ES 的 BM25
      不是一个量纲，同样数值的严格程度完全不同
    - 想扫阈值做参数选择时，必须改代码，不能改配置

    三路参数必须独立：指标库只有个位数，limit=20 对它是「全返回」，
    阈值调到多少都等价；字段库几十个，同样参数严格程度差很远。
    """

    score_threshold: float
    limit: int


@dataclass
class TableRecallConfig:
    """表级路由配置

    priority_weight 是每一点表 priority 加到余弦相似度上的权重：
    有效分数 = 原始分数 + priority × priority_weight。热点表可以凭优先级
    拉回阈值附近的候选，并排在同等原始分数的表之前。
    """

    score_threshold: float
    limit: int
    priority_weight: float


@dataclass
class ValueRecallConfig:
    """ES 取值召回的检索参数

    BM25 分数没有固定上下界，随索引规模、词频和文档长度漂移：同一个 0.6
    在索引很小时可能全部命中，在语料变大后可能过滤掉大半。所以这里不用
    绝对阈值，改为相对 top1 的比例：

    - relative_threshold：保留 score >= relative_threshold × top_score 的命中
    - limit：先取回的候选条数，也是过滤后的上限
    """

    relative_threshold: float
    limit: int


@dataclass
class RerankConfig:
    """cross-encoder 重排参数

    - input_limit：送给 reranker 的候选上限，超过时按「取值命中优先、
      其余按向量分数降序」截取
    - top_n：重排后保留的语义候选字段数。结构必需字段（主外键、指标依赖、
      measure 和时间列）不参与裁剪
    """

    input_limit: int
    top_n: int


@dataclass
class RecallConfig:
    """四路召回各自的检索参数，以及召回后的重排参数"""

    column: RecallChannelConfig
    metric: RecallChannelConfig
    table: TableRecallConfig
    value: ValueRecallConfig
    rerank: RerankConfig


@dataclass
class AppConfig:
    """项目级总配置入口"""

    # 业务时区。日期上下文按这个时区计算「今天」，
    # 不能依赖服务器时区：服务器常跑 UTC，业务在 Asia/Shanghai 时日期会错一天
    timezone: str
    logging: LoggingConfig
    db_meta: DBConfig
    db_dw: DBConfig
    qdrant: QdrantConfig
    embedding: EmbeddingConfig
    reranker: RerankerConfig
    es: ESConfig
    llm: LLMConfig
    recall: RecallConfig
    request_budget: RequestBudgetConfig


# 从当前文件位置回到项目根目录，再定位到 conf/app_config.yaml
project_root = Path(__file__).parents[2]
config_file = project_root / "conf" / "app_config.yaml"

# 先读取本地 .env，让 YAML 中的 ${oc.env:...} 可以解析到敏感配置
load_dotenv(project_root / ".env")

# 读取 YAML 配置内容
context = OmegaConf.load(config_file)

# 根据 AppConfig 生成结构化配置 schema
schema = OmegaConf.structured(AppConfig)

# 把配置结构和配置值合并，再转换成可以直接按属性访问的对象
# OmegaConf.to_object 的返回类型是联合类型，合并过结构化 schema 后实际就是 AppConfig
app_config = cast(AppConfig, OmegaConf.to_object(OmegaConf.merge(schema, context)))

if __name__ == "__main__":
    # 简单测试：验证配置是否能正常读取
    print(app_config.es.host)
