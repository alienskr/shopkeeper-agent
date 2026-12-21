"""评测脚本入口

跑全量标注集，逐条比 gold_result，同时采集中间阶段的召回结果，
算出字段召回率、表召回率和执行准确率。

用法：
    PYTHONPATH=. python eval/run.py
    PYTHONPATH=. python eval/run.py --ids q01,q08
    PYTHONPATH=. python eval/run.py --out eval/report.json

为什么不挂在 pytest 下：一次全量要调十几次 LLM，分钟级耗时。
它属于「改完代码手动跑一次」的工具，不是每次提交都要跑的测试。
接 CI 用第 49 项的门禁脚本，这里先把数据产出来。
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

# 脚本以 `python eval/run.py` 方式运行时，sys.path[0] 是 eval/，
# 导入 app 会失败，所以要先补项目根。这导致下面的 import 都在 sys.path 修改之后，
# 只能整份文件豁免 E402，而不是逐行加 noqa。
# ruff: noqa: E402
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.context import DataAgentContext
from app.agent.graph import graph
from app.agent.state import DataAgentState
from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import (
    dw_mysql_client_manager,
    meta_mysql_client_manager,
)
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.conf.app_config import app_config
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.repositories.qdrant.table_qdrant_repository import TableQdrantRepository
from eval.metrics import average, precision_rate, recall_rate, result_matches
from eval.sql_pattern import judge_structure

QUESTION_FILE = Path(__file__).parent / "questions.yaml"


def load_questions(ids: list[str] | None = None) -> list[dict]:
    """读取标注集，可按 id 过滤"""
    questions = yaml.safe_load(QUESTION_FILE.read_text(encoding="utf-8"))
    if ids:
        wanted = set(ids)
        questions = [item for item in questions if item["id"] in wanted]
    return questions


async def run_one(question: dict) -> dict:
    """跑单条样本，返回评测明细

    每次都用新的 session：某条样本执行失败时，session 里残留的错误事务
    会影响下一条，评测结果就不可信了。

    LLM 服务端偶发「request body did not arrive in time」这类断流，
    重试一次就够了。重试要重开 session，失败那次的连接事务状态已经不可用。
    """
    first = await _run_once(question)
    if _is_transient(first["errors"]):
        print(f"    {question['id']} 遇到服务端断流，重试一次")
        return await _run_once(question)
    return first


# 这些错误来自模型服务端或网络，重试有意义。
# 业务错误（比如配置错、SQL 报错）重试也不会变，重试只是浪费调用次数。
_TRANSIENT_MARKERS = (
    "did not arrive in time",
    "Connection error",
    "ReadTimeout",
    "ConnectTimeout",
    "502",
    "503",
    "504",
)


def _is_transient(errors: list[str]) -> bool:
    return any(marker in error for error in errors for marker in _TRANSIENT_MARKERS)


async def _run_once(question: dict) -> dict:
    """执行一次，不做重试"""
    async with (
        meta_mysql_client_manager.session_factory() as meta_session,
        dw_mysql_client_manager.session_factory() as dw_session,
    ):
        context = DataAgentContext(
            column_qdrant_repository=ColumnQdrantRepository(
                qdrant_client_manager.client
            ),
            embedding_client=embedding_client_manager.client,
            metric_qdrant_repository=MetricQdrantRepository(
                qdrant_client_manager.client
            ),
            table_qdrant_repository=TableQdrantRepository(qdrant_client_manager.client),
            value_es_repository=ValueESRepository(
                es_client_manager.client, index_name=app_config.es.index_name
            ),
            meta_mysql_repository=MetaMySQLRepository(meta_session),
            dw_mysql_repository=DWMySQLRepository(dw_session),
        )
        state = DataAgentState(
            retry_count=0,
            failure_message="",
            degraded=False,
            degraded_reasons=[],
            query=question["question"],
        )

        # custom 给进度和结果事件，values 给每个节点执行后的完整 State。
        # 两个一起开才能既拿到 run_sql 的结果又拿到中间召回结果。
        result_rows: list[dict] = []
        final_state: dict = {}
        errors: list[str] = []

        try:
            async for mode, chunk in graph.astream(
                input=state,
                context=context,
                stream_mode=["custom", "values"],
            ):
                if mode == "custom":
                    if chunk.get("type") == "result":
                        result_rows = chunk.get("data") or []
                    elif chunk.get("type") == "error":
                        errors.append(chunk.get("message", ""))
                elif mode == "values":
                    # values 每步给全量 State，保留最后一份即可
                    final_state = chunk
        except Exception as e:  # noqa: BLE001 - 单条样本失败不能中断整轮评测
            errors.append(f"{type(e).__name__}: {e}")

        return {
            "result_rows": result_rows,
            "errors": errors,
            "degraded": bool(final_state.get("degraded")),
            "degraded_reasons": final_state.get("degraded_reasons") or [],
            # 度量口径与 app/agent/eval_trace.py 的 log_merged 保持一致：
            # 位置都是「merge 之后、filter 之前」。两条路径取同一份数据，
            # 线上日志算出的数字才能和离线评测对上。
            #
            # 不用 recall_column 的原始输出，原因有两个：
            # 1. merge_retrieved_info 会按表补主外键，join 键在 gold_columns 里
            #    但不在 recall 输出里，拿它算会永远漏 join 键、系统性低估召回率。
            # 2. filter_table 是模型判断，掺进来衡量的是模型而不是召回能力。
            "candidate_columns": sorted(
                {
                    column_info["id"]
                    for table_info in (final_state.get("candidate_table_infos") or [])
                    for column_info in table_info["columns"]
                }
            ),
            # 再单独留一份 recall_column 的原始输出，用来看「纯向量召回」和
            # 「召回 + 主外键兜底」差多少。两个数一起看才知道召回瓶颈在哪一段。
            "recall_columns": [
                column_info.id
                for column_info, _score in (
                    final_state.get("retrieved_column_infos") or []
                )
            ],
            "candidate_tables": [
                table_info["name"]
                for table_info in (final_state.get("candidate_table_infos") or [])
            ],
            "final_tables": [
                table_info["name"]
                for table_info in (final_state.get("table_infos") or [])
            ],
            "sql": final_state.get("sql") or "",
        }


def judge(question: dict, run: dict) -> dict:
    """判定单条样本是否通过，并算出各项指标

    两层判定：
    - 结果一致：gold_result 和实际结果对得上
    - 结构正确：SQL 里有该有的聚合和字段，没有不该有的

    两层是独立的。结果对但结构错说明模型碰巧算对了，换个切片就错；
    结构对但结果错说明数据或过滤有问题。两个都记下来才能定位。
    """
    expect = question.get("expect", "answer")
    gold_result = question.get("gold_result") or []
    gold_columns = question.get("gold_columns") or []
    gold_tables = question.get("gold_tables") or []

    got_rows = run["result_rows"]
    errored = bool(run["errors"])

    # 结构判定对所有 answer 样本都算，没配 pattern 的返回「不适用」
    structure = judge_structure(
        run.get("sql") or "",
        question.get("gold_sql_pattern"),
        question.get("forbidden_sql_pattern"),
    )
    structure_applicable = bool(
        question.get("gold_sql_pattern") or question.get("forbidden_sql_pattern")
    )

    if expect == "refuse":
        # 负样本的正确行为是明确拒绝。当前链路还没有这个能力，
        # 只要产出了结果行就算错，报错或空结果算「至少没硬编」，
        # 但也不算通过 —— 空结果和「明确告知无法回答」不是一回事。
        refused = not got_rows
        return {
            "passed": refused,
            "kind": "refuse",
            "detail": "未返回结果" if refused else "硬编了一条 SQL 并返回了结果",
            "column_recall": None,
            "table_recall": None,
            "column_precision": None,
            "raw_recall": None,
            "structure_passed": None,
            "structure_applicable": False,
            "structure_detail": "",
        }

    if errored:
        return {
            "passed": False,
            "kind": "answer",
            "detail": "执行报错：" + " | ".join(run["errors"]),
            "column_recall": recall_rate(gold_columns, run["candidate_columns"]),
            "table_recall": recall_rate(gold_tables, run["candidate_tables"]),
            "column_precision": precision_rate(gold_columns, run["candidate_columns"]),
            "raw_recall": recall_rate(gold_columns, run["recall_columns"]),
            "structure_passed": (
                structure["structure_passed"] if structure_applicable else None
            ),
            "structure_applicable": structure_applicable,
            "structure_detail": format_structure_detail(
                structure, structure_applicable
            ),
        }

    passed = result_matches(gold_result, got_rows)
    missing_columns = sorted(set(gold_columns) - set(run["candidate_columns"]))
    return {
        "passed": passed,
        "kind": "answer",
        "detail": (
            "结果一致" if passed else f"结果不一致：期望 {gold_result}，实际 {got_rows}"
        ),
        "column_recall": recall_rate(gold_columns, run["candidate_columns"]),
        "table_recall": recall_rate(gold_tables, run["candidate_tables"]),
        "column_precision": precision_rate(gold_columns, run["candidate_columns"]),
        # 只看向量召回、不含主外键兜底时的召回率。
        # 它和 column_recall 的差值就是「join 键兜底救回了多少」
        "raw_recall": recall_rate(gold_columns, run["recall_columns"]),
        # 漏召回的字段单独列出来，这是「先修召回还是先修生成」的判断依据
        "missing_columns": missing_columns,
        "structure_passed": (
            structure["structure_passed"] if structure_applicable else None
        ),
        "structure_applicable": structure_applicable,
        "structure_detail": format_structure_detail(structure, structure_applicable),
        "degraded": run["degraded"],
        "degraded_reasons": run["degraded_reasons"],
    }


def format_structure_detail(structure: dict, applicable: bool) -> str:
    """把结构判定结果转成一行可读说明"""
    if not applicable:
        return ""
    missing = structure["missing_patterns"]
    violated = structure["violated_patterns"]
    if not missing and not violated:
        return "结构正确"

    parts = []
    if missing:
        parts.append(f"缺少 {missing}")
    if violated:
        parts.append(f"不该出现 {violated}")
    return "；".join(parts)


def summarize(records: list[dict]) -> dict:
    """汇总成三个核心度量

    字段召回率是天花板：它不达标时执行准确率不可能达标，
    所以这两个数字要一起看，不能只看最后的准确率。
    """
    answers = [record for record in records if record["kind"] == "answer"]
    refusals = [record for record in records if record["kind"] == "refuse"]
    # 只有配了 pattern 的样本才参与结构通过率，分子分母要对齐
    structure_applicable = [
        record for record in answers if record.get("structure_applicable")
    ]

    return {
        "total": len(records),
        "answer_count": len(answers),
        "refuse_count": len(refusals),
        "field_recall": average([record["column_recall"] for record in answers]),
        "raw_field_recall": average([record["raw_recall"] for record in answers]),
        "table_recall": average([record["table_recall"] for record in answers]),
        "field_precision": average([record["column_precision"] for record in answers]),
        "exec_accuracy": (
            sum(1 for record in answers if record["passed"]) / len(answers)
            if answers
            else None
        ),
        "structure_accuracy": (
            sum(1 for record in structure_applicable if record["structure_passed"])
            / len(structure_applicable)
            if structure_applicable
            else None
        ),
        "structure_count": len(structure_applicable),
        "refuse_accuracy": (
            sum(1 for record in refusals if record["passed"]) / len(refusals)
            if refusals
            else None
        ),
    }


def summarize_by_metric(records: list[dict]) -> dict[str, dict]:
    """按指标聚合，这是第 43 项的主视图

    「每个指标至少 3 条标准问题」的意义就在这里：只看整体准确率，
    一个指标全错但其它样本全对时会显得还行；按指标看才能发现
    「AOV 的三条全挂了」。

    结果通过率和结构通过率分开统计：
    - 结果错、结构对：数据或过滤有问题
    - 结果对、结构错：碰巧算对了，换个切片就错，最危险
    """
    groups: dict[str, list[dict]] = {}
    for record in records:
        metric = record.get("metric")
        if metric:
            groups.setdefault(metric, []).append(record)

    summary: dict[str, dict] = {}
    for metric, group in groups.items():
        structure_group = [
            record for record in group if record.get("structure_applicable")
        ]
        summary[metric] = {
            "count": len(group),
            "result_passed": sum(1 for record in group if record["passed"]),
            "structure_passed": sum(
                1 for record in structure_group if record["structure_passed"]
            ),
            "structure_count": len(structure_group),
            # 结果对但结构错，单独计数。这是最需要关注的组合
            "silent_wrong": sum(
                1
                for record in group
                if record["passed"] and record.get("structure_passed") is False
            ),
        }
    return summary


def format_rate(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def print_report(records: list[dict], summary: dict, verbose: bool = False) -> None:
    """打印明细和汇总

    失败样本永远展开打印：失败原因里带着期望值和实际值，
    这是排查的入口，截断掉就看不出来了。
    """
    print()
    print(
        f"{'ID':<5}{'难度':<7}{'归因':<10}{'结果':<6}{'结构':<6}{'字段召回':<10}{'表召回':<9}说明"
    )
    print("-" * 102)
    for record in records:
        mark = "通过" if record["passed"] else "失败"
        # 结构列：- 表示这条不要求结构断言
        if record.get("structure_applicable"):
            structure_mark = "通过" if record["structure_passed"] else "失败"
        else:
            structure_mark = "-"
        detail = record["detail"]
        if not record["passed"] or verbose or record.get("structure_passed") is False:
            shown = detail
        else:
            shown = detail[:40]
        print(
            f"{record['id']:<5}"
            f"{record['difficulty']:<7}"
            f"{record['stage']:<10}"
            f"{mark:<6}"
            f"{structure_mark:<6}"
            f"{format_rate(record['column_recall']):<10}"
            f"{format_rate(record['table_recall']):<9}"
            f"{shown}"
        )
        # 结构失败时把原因单列一行，否则要翻 SQL 才知道缺了什么
        if record.get("structure_passed") is False:
            print(f"     结构：{record['structure_detail']}")
        if verbose and record.get("sql"):
            print(f"     SQL: {' '.join(record['sql'].split())}")

    # 按指标聚合。只看整体准确率会掩盖「某个指标全挂」
    metric_summary = summarize_by_metric(records)
    if metric_summary:
        print()
        print("按指标统计（第 43 项主视图）")
        print(
            f"{'指标':<8}{'样本':<6}{'结果通过':<10}{'结构通过':<10}{'结果对结构错':<14}"
        )
        print("-" * 50)
        for metric, data in sorted(metric_summary.items()):
            structure_text = (
                f"{data['structure_passed']}/{data['structure_count']}"
                if data["structure_count"]
                else "-"
            )
            print(
                f"{metric:<8}{data['count']:<6}"
                f"{data['result_passed']}/{data['count']:<8}"
                f"{structure_text:<10}"
                f"{data['silent_wrong']:<14}"
            )
        if any(data["silent_wrong"] for data in metric_summary.values()):
            print(
                "  「结果对结构错」= 模型碰巧算对了，换个时间切片就会错，优先查这一类。"
            )

    print()
    print("汇总")
    print(
        f"  样本数          {summary['total']}（正样本 {summary['answer_count']}，负样本 {summary['refuse_count']}）"
    )
    print(
        f"  字段召回率      {format_rate(summary['field_recall'])}   <- 天花板，先看这个（含主外键兜底）"
    )
    print(
        f"  纯向量召回率    {format_rate(summary['raw_field_recall'])}   <- 不含 join 键兜底，两者差值=兜底救回的量"
    )
    print(f"  表召回率        {format_rate(summary['table_recall'])}")
    print(
        f"  字段召回精度    {format_rate(summary['field_precision'])}   <- 噪声指标，低不代表差"
    )
    print(f"  执行准确率      {format_rate(summary['exec_accuracy'])}")
    if summary["structure_count"]:
        print(
            f"  结构准确率      {format_rate(summary['structure_accuracy'])}"
            f"   <- {summary['structure_count']} 条配了 SQL 结构断言"
        )
    print(
        f"  拒绝率          {format_rate(summary['refuse_accuracy'])}   <- 负样本正确拒绝的比例"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="跑标注集评测")
    parser.add_argument("--ids", help="只跑指定 id，逗号分隔")
    parser.add_argument("--out", help="把明细写入 JSON 文件")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="打印每条样本的 SQL"
    )
    args = parser.parse_args()

    ids = [item.strip() for item in args.ids.split(",")] if args.ids else None
    questions = load_questions(ids)
    if not questions:
        print("没有匹配的样本")
        return

    qdrant_client_manager.init()
    embedding_client_manager.init()
    es_client_manager.init()
    meta_mysql_client_manager.init()
    dw_mysql_client_manager.init()

    records: list[dict] = []
    try:
        for index, question in enumerate(questions, start=1):
            print(f"[{index}/{len(questions)}] {question['id']} {question['question']}")
            run = await run_one(question)
            verdict = judge(question, run)
            records.append(
                {
                    "id": question["id"],
                    "question": question["question"],
                    "difficulty": question["difficulty"],
                    "stage": question["stage"],
                    # 归属指标。没配的样本不参与按指标聚合
                    "metric": question.get("metric"),
                    "sql": run["sql"],
                    "result_rows": run["result_rows"],
                    # 两个字段集合都落盘：candidate 用于算召回率，
                    # recall 用于分析「纯向量召回」缺在哪
                    "candidate_columns": run["candidate_columns"],
                    "recall_columns": run["recall_columns"],
                    "candidate_tables": run["candidate_tables"],
                    "final_tables": run["final_tables"],
                    **verdict,
                }
            )
    finally:
        await qdrant_client_manager.close()
        await es_client_manager.close()
        await meta_mysql_client_manager.close()
        await dw_mysql_client_manager.close()

    summary = summarize(records)
    print_report(records, summary, verbose=args.verbose)

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {"summary": summary, "records": records},
                ensure_ascii=False,
                indent=2,
                # 数据库返回的 Decimal、datetime 都不是 JSON 原生类型，
                # default=str 把它们转成字符串落盘，够离线分析用
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"\n明细已写入 {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
