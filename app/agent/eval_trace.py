"""
链路采集点

评测和线上复盘需要同一批中间结果：召回了哪些字段、候选池里有哪些表、
最终执行返回几行。没有固定格式的采集点，两边会各自拼字符串，
算出来的召回率对不上，而且没人会发现。

这里统一三件事：
1. 记什么 —— 各阶段输出哪些 id
2. 什么格式 —— `[recall] stage=column count=12 ids=a,b,c` 这种 kv 形式，
   能被 grep 关键字和正则直接解析，不需要写日志解析器
3. 什么级别 —— 全部 INFO。采集点是常规观测数据，不是异常信号；
   用 DEBUG 的话线上默认级别看不到，复盘时就没有数据了

两类采集点：

**链路指标**（第 45 项）—— `log_recall` / `log_merged` / `log_exec`。
用于算字段召回率、表召回率、执行准确率。回答「系统召回得好不好」。

**请求归档**（第 50 项）—— `log_request` / `log_sql` / `log_outcome`。
用于失败样本回流：一次请求的原始问题是什么、生成了什么 SQL、最后成没成功。
回答「这句话答错了，要不要加进标注集」。没有这三行，`[recall]` 那堆 id
就没法和具体问题对应上。

为什么不直接把 State 整个序列化打出来：
State 里有 ColumnInfo 这类完整实体，一条问题打出来几十 KB。
采集只需要 id 集合，体积小两个数量级，而且没有隐私字段混进去的风险。
"""

from collections.abc import Iterable

from app.core.log import logger


def _join_ids(ids: Iterable[str]) -> str:
    """把 id 集合拼成逗号分隔，排序保证同一批数据两次记录的顺序一致

    有序才能做 diff：对比两次运行的日志，顺序不同会产生大量假变更。
    空集合返回 `-` 而不是空串，否则日志里 `ids=` 后面什么都没有，
    分不清是「命中 0 个」还是「这行日志被截断了」。
    """
    id_list = sorted(ids)
    return ",".join(id_list) if id_list else "-"


def log_recall(
    stage: str,
    ids: Iterable[str],
    scores: dict[str, float] | None = None,
) -> None:
    """记录一路召回的命中结果

    stage 取值见各召回节点：column / metric / value / table。
    这是字段召回率、表召回率的原始输入。

    scores 按 id 输出召回分数，用来分析「召回了但后续没被选中」的样本：
    只看 id 分不清是分数本来就低，还是模型判断剔掉了。格式与 ids 一样
    按 id 排序，方便两次运行做 diff。
    """
    id_list = list(ids)
    line = f"[recall] stage={stage} count={len(id_list)} ids={_join_ids(id_list)}"
    if scores:
        score_text = ",".join(f"{key}:{scores[key]:.3f}" for key in sorted(scores))
        line += f" scores={score_text}"
    logger.info(line)


def log_merged(columns: Iterable[str], tables: Iterable[str]) -> None:
    """记录合并后的候选池

    时机是 merge_retrieved_info 之后、filter 之前。
    召回率的口径就定在这个位置：主外键已经补齐、模型还没有裁剪。
    用 recall_column 的原始输出算会漏掉 join 键，用 filter 之后的结果算
    衡量的是模型判断而不是召回能力。
    """
    column_ids = list(columns)
    table_names = list(tables)
    logger.info(
        f"[recall] stage=merged columns={len(column_ids)} tables={len(table_names)} "
        f"column_ids={_join_ids(column_ids)} table_names={_join_ids(table_names)}"
    )


def log_rerank(
    before: int, after: int, skipped: str = "", elapsed: float = 0.0
) -> None:
    """记录一次 cross-encoder 重排的输入和输出规模

    skipped 非空表示本次没有调用 reranker：
    - small_pool：候选数不超过 top_n，无需裁剪
    - budget：rerank 阶段预算不足
    - error：服务不可用或返回非法，已回退到召回分数顺序
    重排耗时和前面 log_stage 的口径一致，用来回看 rerank 阶段预算是否合理。
    """
    logger.info(
        f"[rerank] before={before} after={after} "
        f"skipped={skipped or '-'} elapsed={elapsed:.2f}s"
    )


def log_exec(row_count: int) -> None:
    """记录执行返回的行数

    只记行数不记数据：算执行准确率比对的是内容，但日志里存全量结果
    体积大、含业务数据。行数用于快速判断「空结果 / 单值 / 明细」三类形态，
    需要内容时按 request_id 回溯。
    """
    logger.info(f"[exec] rows={row_count}")


def log_request(query: str) -> None:
    """记录用户原始问题

    这是失败样本回流（第 50 项）的入口：没有原始问题，日志里那堆召回 id 和
    SQL 没法还原成「哪句话答错了」。

    用户问题属于业务文本，写日志要注意：
    - 用 kv 形式而不是拼接，方便脚本解析
    - 问题里如果有换行会破坏单行日志，这里压成单行
    - 不截断：截断后的问法没法作为标注样本复用
    """
    single_line = " ".join(query.split())
    logger.info(f"[request] query={single_line}")


def log_sql(sql: str, stage: str) -> None:
    """记录 SQL 和它的来源阶段

    stage 区分 generate 和 correct：校正过的 SQL 和首次生成的 SQL
    质量含义不同，失败归因时要能分开看。
    SQL 压成单行，避免多行书写破坏日志的行结构。
    """
    single_line = " ".join(sql.split())
    logger.info(f"[sql] stage={stage} text={single_line}")


def log_outcome(
    success: bool,
    degraded: bool = False,
    failure: str = "",
) -> None:
    """记录一次请求的最终结论

    这是「这个请求是成功还是失败」的唯一权威记录。
    没有这一行，脚本就要靠「有没有 [exec] rows=」来猜，
    而降级、安全审计拒绝、重试耗尽这些路径都不会产生 rows。

    失败原因压成单行，避免异常信息里的换行破坏日志结构。
    """
    reason = " ".join(failure.split())
    logger.info(
        f"[outcome] success={int(success)} degraded={int(degraded)} reason={reason or '-'}"
    )


def log_stage(stage: str, elapsed: float) -> None:
    """记录一个阶段或节点的实际耗时

    请求级预算（第 58 项）的数字不能拍脑袋定。先记录真实耗时，
    观察召回 / 过滤 / SQL 三段的分布，再决定预算和需要优化哪一段。
    单位是秒，保留两位小数足够做趋势对比。
    """
    logger.info(f"[stage] name={stage} elapsed={elapsed:.2f}s")
