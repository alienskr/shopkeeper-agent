"""
电商问数 Agent 状态定义

State 是 LangGraph 各节点之间传递和更新的共享数据
本章在用户原始问题之外，新增关键词列表和三路召回结果
并把召回到的实体整理成后续提示词更容易消费的表信息和指标信息
SQL 生成闭环会继续写入候选 SQL 以及校验错误信息，用于控制校正或执行分支
"""

from typing import Annotated, TypedDict, cast

from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.entities.value_info import ValueInfo


def merge_reasons(left: list[str], right: list[str]) -> list[str]:
    """累加降级原因

    三路召回并行执行，各自可能失败。没有 reducer 的话，
    并行分支的返回值会互相覆盖，最后只剩一个节点的失败原因。
    """
    return (left or []) + [
        reason for reason in (right or []) if reason not in (left or [])
    ]


def merge_degraded(left: bool | None, right: bool | None) -> bool:
    """合并降级标记

    并行分支里只要有一个失败就要标记为降级，用 or 合并。
    LangGraph 对非 reducer 的键要求「每步最多一个分支写入」，
    三路同时失败会直接抛 InvalidUpdateError，所以这个键也必须挂 reducer。
    """
    return bool(left) or bool(right)


class MetricInfoState(TypedDict):
    """面向 SQL 生成提示词的指标信息"""

    name: str
    description: str
    # 指标依赖的字段 id，用来提示模型不要脱离业务口径随意计算
    relevant_columns: list[str]
    alias: list[str]
    # 结构化口径。三者齐备时程序可直接按模板拼 SQL，
    # 不需要依赖模型对 description 的理解。
    type: str | None
    expr: str | None
    filters: list[str] | None


class ColumnInfoState(TypedDict):
    """表上下文中的字段信息"""

    # 表名.字段名。指标依赖字段用这个 id 表达，两个 filter 的结果对账也靠它
    id: str
    name: str
    type: str
    role: str
    # 静态示例：构建时从数仓抽样得到，写进元数据库，是所有字段都有的固定样本
    examples: list
    # 动态取值：运行时从 ES 全文索引召回的真实值，只有配置了 sync 的字段才有
    # 和 examples 分开是因为两者语义不同：examples 是「这个字段大概长什么样」，
    # retrieved_values 是「用户这个问题里提到的值确实存在于这个字段」
    retrieved_values: list
    description: str
    alias: list[str]


class TableInfoState(TypedDict):
    """SQL 生成阶段真正传给模型的表结构上下文"""

    name: str
    role: str
    description: str
    columns: list[ColumnInfoState]


class DateInfoState(TypedDict):
    """SQL 生成阶段使用的当前日期上下文"""

    date: str
    weekday: str
    quarter: str


class DBInfoState(TypedDict):
    """SQL 生成阶段使用的数据库环境信息"""

    dialect: str
    version: str


class DataAgentState(TypedDict):
    """一次问数链路中的核心状态"""

    query: str  # 用户输入的查询
    keywords: list[str]  # 抽取的关键词
    # 召回结果统一存 (实体, 分数) 元组。分数是 Qdrant 余弦相似度或 ES BM25，
    # 只用于排序、截断和日志分析，不写进实体，避免随 asdict 进入 payload / _source。
    # 表召回分数包含 priority × priority_weight 的加成；各通道分数不是同一量纲，
    # 只在本通道内比较。
    retrieved_table_infos: list[tuple[TableInfo, float]]
    retrieved_column_infos: list[tuple[ColumnInfo, float]]  # 检索到的字段信息
    retrieved_metric_infos: list[tuple[MetricInfo, float]]  # 检索到的指标信息
    retrieved_value_infos: list[tuple[ValueInfo, float]]  # 检索到的取值信息

    table_infos: list[TableInfoState]  # 合并和补齐后的表结构上下文
    # 过滤前的完整候选池。filter_table 会从这个池子里裁剪，
    # 对账节点需要它把被误剔的指标依赖字段找回来。
    candidate_table_infos: list[TableInfoState]
    metric_infos: list[MetricInfoState]  # 合并后的指标上下文
    date_info: DateInfoState  # 当前日期 星期和季度信息
    db_info: DBInfoState  # 数据库方言和版本信息

    sql: str  # 生成或校正后的SQL

    error: str  # 校验SQL时出现的错误信息
    # 修正次数。validate_sql 失败后进入 correct_sql 时累加，
    # 达到上限就不再循环，转为明确的失败结果而不是无限重试
    retry_count: int
    # 校验连续失败的最终结论。非空表示链路已经放弃执行，run_sql 不再查询
    failure_message: str
    # 是否发生过降级。某个召回节点失败时会置 True，结果在残缺上下文上生成。
    # 并行分支用 or 合并，避免「每步只能有一个分支写该键」的限制。
    degraded: Annotated[bool, merge_degraded]
    # 哪些环节降级了，以及各自的原因。并行分支用 reducer 累加，避免互相覆盖
    degraded_reasons: Annotated[list[str], merge_reasons]


def new_agent_state(query: str) -> DataAgentState:
    """构造一次问数链路的初始 State

    DataAgentState 声明的是整条链路的完整形状，入口只能填已知项，
    其余键由各节点逐步写回。TypedDict 的构造签名要求所有键都存在，
    所以这里显式 cast：运行期它就是一个普通 dict，LangGraph 按需补键。
    """
    return cast(
        DataAgentState,
        {
            "query": query,
            "retry_count": 0,
            "failure_message": "",
            "degraded": False,
            "degraded_reasons": [],
        },
    )
