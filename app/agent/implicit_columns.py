"""
确定性字段补齐（第 26 项档 1）

召回是单向推进的：`recall_column` 漏掉的字段，后面没有任何一步会回头发现。
对比 `validate_sql → correct_sql` 能回头，是因为 EXPLAIN 会报错，那是明确信号。
「漏字段」没有等价信号 —— 只有理解问题语义才知道需要哪些字段，
而判断这件事的成本等于再调一次 LLM。

所以不判定，直接按角色无条件补齐。

补两类：

1. `role=measure` —— 数量和金额字段。「销售额」「销量」这类问法只有少数几个落点，
   阈值挡掉一个就是静默错答案。当前项目 measure 只有两个，全带上对 prompt 长度
   的影响可忽略。

2. 时间维度表的日期粒度列 —— 「最近三个月」「哪个月最好」这类问法需要 year/month/day，
   它们通常是 `sync: false` 的 dimension：既不会被 ES 取值召回命中，也不在主外键
   兜底范围内，只能靠向量召回。`dim_date` 表这种整表都是时间语义的，直接按表识别。

为什么不补 dimension：数量多（当前 13 个），全带上会把候选池从 5 个撑到 18 个，
`filter_table` 的负担和出错概率都跟着涨。measure 和时间列漏掉的代价远大于多带的代价，
dimension 不是。

这里补的是「候选池输入」，不是「最终上下文」。补进来的字段仍然要经过 filter_table，
模型仍然可以判定某个字段这次不需要。区别在于：它在候选池里，filter 有得选；
不在候选池里，filter 连选的资格都没有。
"""

from app.agent.state import ColumnInfoState
from app.core.log import logger
from app.entities.column_info import ColumnInfo

# 什么角色的字段无条件补。
# 只有 measure：数量可控，漏一个就是答错。
IMPLICIT_ROLES = ("measure",)

# 整表都是时间语义的表，表内所有字段视为时间列。
# 用表名硬编码是当前项目的现实：dim_date 是唯一的日期维表。
# 以后加更多时间表时改成配置项，现在不值得为一张表引入配置。
TIME_TABLE_NAMES = ("dim_date",)


def is_implicit_column(column_info: ColumnInfo) -> bool:
    """判断一个字段是否属于「无条件补齐」的范围"""
    if column_info.role in IMPLICIT_ROLES:
        return True
    return column_info.table_id in TIME_TABLE_NAMES


def collect_missing(
    existing_columns: dict[str, list[ColumnInfo]],
    implicit_columns: list[ColumnInfo],
) -> list[ColumnInfo]:
    """挑出还没进候选池的确定性字段

    existing_columns 的 key 是 table_id，value 是该表当前已有字段。
    只返回真正缺的，已经在池子里的不重复加。
    """
    missing: list[ColumnInfo] = []
    for column_info in implicit_columns:
        present = existing_columns.get(column_info.table_id) or []
        if column_info.id not in {column.id for column in present}:
            missing.append(column_info)
    return missing


def to_state(column_info: ColumnInfo) -> ColumnInfoState:
    """把实体转成表上下文用的结构

    补齐字段没有 ES 召回的取值，retrieved_values 为空；
    examples 是构建时抽样的静态样本，照常带上。
    """
    return ColumnInfoState(
        id=column_info.id,
        name=column_info.name,
        type=column_info.type,
        role=column_info.role,
        examples=list(column_info.examples or []),
        retrieved_values=[],
        description=column_info.description,
        alias=column_info.alias,
    )


def log_added(added: list[ColumnInfo]) -> None:
    """记录补了哪些字段

    这个明细是第 47 项失败归因的输入：如果补的数量长期很高，
    说明向量召回对这些角色覆盖不足，该调阈值或补别名。
    """
    if not added:
        return
    logger.info(
        f"[recall] stage=implicit_added count={len(added)} "
        f"ids={','.join(sorted(column.id for column in added))}"
    )
