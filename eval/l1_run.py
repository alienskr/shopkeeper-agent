"""L1 仓储层评测

不调 LLM、不过图，只验证「这个输入能不能召回这个字段」。
秒级跑完，适合每次改动都跑。

用法：
    PYTHONPATH=. python eval/l1_run.py
    PYTHONPATH=. python eval/l1_run.py --kind column
    PYTHONPATH=. python eval/l1_run.py --threshold 0.5 --limit 30
    PYTHONPATH=. python eval/l1_run.py -v

为什么 L1 先做：它没有随机性。同样的 embedding 输入永远同样的 top-k，
失败就是真的失败，不是模型抽风。全链路评测（eval/run.py）里那些 400 断流、
格式漂移的噪声，在 L1 里全都没有。

失败会以非 0 退出码结束，可以直接挂 pre-commit。
"""

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

# 脚本以 `python eval/l1_run.py` 运行，sys.path[0] 是 eval/，
# 导入 app 会失败，需要先补项目根。这导致下面的 import 都在 sys.path 修改之后，
# 只能整份文件豁免 E402。
# ruff: noqa: E402
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import dw_mysql_client_manager
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.conf.app_config import app_config
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from eval.l1_cases import (
    Case,
    column_cases,
    handwritten_cases,
    load_meta_config,
    metric_cases,
    value_cases,
)

CONFIG_PATH = PROJECT_ROOT / "conf" / "meta_config.yaml"
# 每个 sync 字段抽几个值做用例。抽太多用例数膨胀，抽太少覆盖不到不同的取值形态。
SAMPLES_PER_COLUMN = 3
# 手工用例失败只报告不阻断：它衡量的是别名覆盖率，不是链路 bug
NON_BLOCKING_SOURCES = {"handwritten"}


async def load_value_samples(meta_config) -> dict[str, list[str]]:
    """从数仓抽样 sync 字段的真实值

    这些值在构建时已经写进 ES 索引，所以「用这个值搜必须搜回这个字段」
    是确定成立的前提。任何一条不成立都是真 bug。
    """
    samples: dict[str, list[str]] = {}
    async with dw_mysql_client_manager.session_factory() as session:
        repository = DWMySQLRepository(session)
        for table in meta_config.tables:
            for column in table.columns:
                if not column.sync:
                    continue
                values = await repository.get_column_values(
                    table.name, column.name, SAMPLES_PER_COLUMN
                )
                # 转成字符串：ES 里的 value 字段是 text 类型
                cleaned = [str(value) for value in values if value is not None]
                if cleaned:
                    samples[f"{table.name}.{column.name}"] = cleaned
    return samples


async def run_case(
    case: Case,
    threshold: float,
    limit: int,
    column_repository: ColumnQdrantRepository,
    metric_repository: MetricQdrantRepository,
    value_repository: ValueESRepository,
    value_relative_threshold: float,
) -> dict:
    """执行一条用例，返回是否命中以及实际召回结果

    error 单独记：仓储抛异常和「没召回」是两类问题，
    前者是链路坏了，后者是召回质量不够，修法完全不同。
    """
    try:
        if case.kind == "value":
            # ES 全文检索直接吃关键词，不需要 embedding；
            # threshold 对向量召回的绝对阈值，取值侧用相对 top_score 的阈值
            result = await value_repository.search(
                case.query,
                relative_threshold=value_relative_threshold,
                limit=limit,
            )
            actual_ids = [value_info.column_id for value_info, _score in result]
        else:
            embedding = await embedding_client_manager.client.aembed_query(case.query)
            if case.kind == "metric":
                result = await metric_repository.search(
                    embedding, score_threshold=threshold, limit=limit
                )
                actual_ids = [metric_info.id for metric_info, _score in result]
            else:
                result = await column_repository.search(
                    embedding, score_threshold=threshold, limit=limit
                )
                actual_ids = [column_info.id for column_info, _score in result]
    except Exception as e:  # noqa: BLE001 - 单条用例失败不能中断整轮
        return {
            "passed": False,
            "actual_ids": [],
            "error": f"{type(e).__name__}: {e}",
            "rank": None,
        }

    hit = case.expect_id in actual_ids
    return {
        "passed": hit,
        "actual_ids": actual_ids,
        # 排名。命中用例里排第几。排名靠后说明这个词的向量区分度差，比「没命中」更隐蔽
        "rank": actual_ids.index(case.expect_id) + 1 if hit else None,
        # 命中的原始点数 vs 去重后的字段数。一个字段有 name/alias/desc 三个向量点，
        # limit=20 时单个字段可能占掉多个名额，实际覆盖的字段数远小于 limit。
        # 这个数字决定 limit 该设多大 —— 是第 46 项扫参数时要看的。
        "raw_points": len(actual_ids),
        "unique_fields": len(set(actual_ids)),
        "error": None,
    }


def describe_failure(case: Case, result: dict) -> str:
    """生成一行可读的失败说明"""
    if result["error"]:
        return f"异常 {result['error']}"
    if not result["actual_ids"]:
        return "没有召回任何结果，检查集合是否为空、阈值是否过严"
    top = result["actual_ids"][:3]
    return f"top-3 是 {top}"


async def collect_records(
    kinds: list[str] | None,
    threshold: float,
    limit: int,
    include_samples: bool,
    verbose: bool = False,
    value_relative_threshold: float | None = None,
) -> list[dict]:
    """跑用例并返回逐条记录

    和打印逻辑分开：门禁（eval/gate.py）需要的是结构化数据，
    CLI 需要的是可读输出。两边共用这一份执行逻辑，口径不会分叉。
    """
    meta_config = load_meta_config(CONFIG_PATH)
    if value_relative_threshold is None:
        value_relative_threshold = app_config.recall.value.relative_threshold

    qdrant_client_manager.init()
    embedding_client_manager.init()
    es_client_manager.init()

    cases: list[Case] = []
    if kinds is None or "column" in kinds:
        cases.extend(column_cases(meta_config))
        cases.extend(handwritten_cases())
    if kinds is None or "metric" in kinds:
        cases.extend(metric_cases(meta_config))
    if (kinds is None or "value" in kinds) and include_samples:
        dw_mysql_client_manager.init()
        try:
            samples = await load_value_samples(meta_config)
        finally:
            await dw_mysql_client_manager.close()
        cases.extend(value_cases(samples))

    if not cases:
        return []

    column_repository = ColumnQdrantRepository(qdrant_client_manager.client)
    metric_repository = MetricQdrantRepository(qdrant_client_manager.client)
    value_repository = ValueESRepository(
        es_client_manager.client, index_name=app_config.es.index_name
    )

    records: list[dict] = []
    try:
        for index, case in enumerate(cases, start=1):
            if verbose:
                print(
                    f"[{index}/{len(cases)}] {case.kind} {case.query} -> {case.expect_id}"
                )
            result = await run_case(
                case,
                threshold,
                limit,
                column_repository,
                metric_repository,
                value_repository,
                value_relative_threshold,
            )
            records.append({**case.__dict__, **result})
    finally:
        await qdrant_client_manager.close()
        await es_client_manager.close()

    return records


def summarize(records: list[dict]) -> dict:
    """把逐条记录汇总成门禁要比的几个数字

    分两组：
    - integrity：自证式用例（name/alias/sample），只该在链路坏了时下降
    - recall：真召回用例（handwritten），衡量检索质量
    """
    by_source: dict[str, list[dict]] = {}
    for record in records:
        by_source.setdefault(record["source"], []).append(record)

    def pass_rate(source: str) -> float | None:
        group = by_source.get(source)
        if not group:
            return None
        return sum(1 for record in group if record["passed"]) / len(group)

    point_counts = [r["raw_points"] for r in records if r["raw_points"]]
    unique_counts = [r["unique_fields"] for r in records if r["unique_fields"]]

    return {
        "total": len(records),
        # 三路自证式用例的通过率。正常应该是 1.0，下降说明写入或读取链路坏了
        "integrity_name": pass_rate("name"),
        "integrity_alias": pass_rate("alias"),
        "integrity_sample": pass_rate("sample"),
        # 真召回率。这是第 48 项里唯一有区分度的数字
        "recall_handwritten": pass_rate("handwritten"),
        # 候选池密度：平均返回多少 point / 去重后多少字段
        "avg_points": sum(point_counts) / len(point_counts) if point_counts else None,
        "avg_fields": (
            sum(unique_counts) / len(unique_counts) if unique_counts else None
        ),
    }


def config_hash(path: Path) -> str:
    """元数据配置的 sha256

    改别名、改 sync、改指标依赖字段都会影响召回，这类改动比代码改动隐蔽。
    基线里存这个 hash，配置变了就强制重新评估，不能拿旧基线比新配置。
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


async def main() -> None:
    parser = argparse.ArgumentParser(description="L1 仓储层召回评测")
    parser.add_argument(
        "--kind", choices=["column", "metric", "value"], help="只跑某一类"
    )
    parser.add_argument("--threshold", type=float, default=0.6, help="向量检索阈值")
    parser.add_argument("--limit", type=int, default=20, help="每个关键词返回条数")
    parser.add_argument(
        "--value-relative-threshold",
        type=float,
        default=None,
        help="取值召回的相对阈值，默认读 recall.value.relative_threshold",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="打印全部用例")
    parser.add_argument(
        "--no-samples", action="store_true", help="跳过取值用例（不连数仓）"
    )
    parser.add_argument(
        "--json", action="store_true", help="输出 JSON 摘要，供门禁使用"
    )
    args = parser.parse_args()

    kinds = [args.kind] if args.kind else None
    records = await collect_records(
        kinds=kinds,
        threshold=args.threshold,
        limit=args.limit,
        include_samples=not args.no_samples,
        verbose=args.verbose,
        value_relative_threshold=args.value_relative_threshold,
    )
    if not records:
        print("没有生成任何用例，检查配置路径和 --kind 参数")
        return

    summary = summarize(records)

    if args.json:
        # 门禁模式：只吐 JSON，不打印人类可读内容。
        # 调用方解析 stdout，不用去摸日志或临时文件。
        print(
            json.dumps(
                {
                    "summary": summary,
                    "config_hash": config_hash(CONFIG_PATH),
                    "threshold": args.threshold,
                    "limit": args.limit,
                },
                ensure_ascii=False,
            )
        )
        # JSON 模式也保留退出码语义：自证式用例失败就是链路坏了
        integrity_failed = any(
            summary[key] is not None and summary[key] < 1.0
            for key in ("integrity_name", "integrity_alias", "integrity_sample")
        )
        sys.exit(1 if integrity_failed else 0)

    print_records(records, summary)


def print_records(records: list[dict], summary: dict) -> None:
    """打印人读报告，并按是否阻断设置退出码

    和 collect_records/summarize 分开：门禁只要 JSON 摘要，
    CLI 要这份可读报告。两边的执行和统计逻辑共用。
    """
    by_source: dict[str, list[dict]] = {}
    for record in records:
        by_source.setdefault(record["source"], []).append(record)

    print()
    print("【链路完整性】自证式用例，分数恒为 1.0。失败即写入/读取链路坏了")
    print(f"{'来源':<12}{'用例数':<8}{'通过':<8}{'通过率':<10}")
    print("-" * 42)
    self_proving = [r for r in records if r["source"] in ("name", "alias", "sample")]
    for source in ["name", "alias", "sample"]:
        group = by_source.get(source)
        if not group:
            continue
        passed = sum(1 for record in group if record["passed"])
        print(f"{source:<12}{len(group):<8}{passed:<8}{passed / len(group) * 100:.1f}%")

    print()
    print("【检索质量】真召回用例，分数随语义远近浮动。这才是召回率")
    print(f"{'来源':<12}{'用例数':<8}{'通过':<8}{'通过率':<10}")
    print("-" * 42)
    handwritten = by_source.get("handwritten") or []
    if handwritten:
        passed = sum(1 for record in handwritten if record["passed"])
        print(
            f"{'handwritten':<12}{len(handwritten):<8}{passed:<8}"
            f"{passed / len(handwritten) * 100:.1f}%"
        )
    else:
        print("（本次没有跑手工用例）")

    # 把自证式 100% 当成召回质量是误读，报告里显式提醒
    if self_proving and all(record["passed"] for record in self_proving):
        print()
        print(
            "注意：上面的 100% 只说明向量/索引写入读取正常。"
            "用例的查询词就是向量点文本本身，余弦相似度恒为 1.0，不构成召回质量证据。"
        )

    failures = [record for record in records if not record["passed"]]
    blocking = [
        record for record in failures if record["source"] not in NON_BLOCKING_SOURCES
    ]

    if failures:
        print()
        print(
            f"失败 {len(failures)} 条"
            f"（阻断 {len(blocking)}，仅报告 {len(failures) - len(blocking)}）"
        )
        print(f"{'类型':<8}{'来源':<12}{'查询词':<20}{'期望':<28}说明")
        print("-" * 110)
        for record in failures:
            case = Case(
                kind=record["kind"],
                query=record["query"],
                expect_id=record["expect_id"],
                source=record["source"],
            )
            print(
                f"{record['kind']:<8}"
                f"{record['source']:<12}"
                f"{record['query']:<20}"
                f"{record['expect_id']:<28}"
                f"{summarize(case, record)}"
            )
    else:
        print()
        print("全部通过")

    # 排名分布：命中的用例里排第几。排第 10 名的命中，比排第 1 名的更脆弱
    ranks = [record["rank"] for record in records if record["rank"]]
    if ranks:
        print()
        print(
            "命中排名分布："
            + "  ".join(
                f"top{rank}: {count}" for rank, count in sorted(Counter(ranks).items())
            )
        )

    # 检索结果的膨胀率。raw_points / unique_fields 越大，
    # 说明单个字段占用的名额越多，limit 的有效覆盖率越低。
    point_counts = [record["raw_points"] for record in records if record["raw_points"]]
    unique_counts = [
        record["unique_fields"] for record in records if record["unique_fields"]
    ]
    if point_counts and unique_counts:
        avg_points = sum(point_counts) / len(point_counts)
        avg_unique = sum(unique_counts) / len(unique_counts)
        print(
            f"检索结果密度：平均返回 {avg_points:.1f} 个 point，"
            f"去重后 {avg_unique:.1f} 个字段（比例 {avg_points / avg_unique:.2f}）"
        )
        print("  比例越高，limit 的有效覆盖率越低。第 46 项扫 limit 时要看这个数。")

    sys.exit(1 if blocking else 0)


if __name__ == "__main__":
    asyncio.run(main())
