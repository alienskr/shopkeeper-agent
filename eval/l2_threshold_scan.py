"""L2 节点层阈值扫描

直接调 `recall_column` 节点本身，不是调仓储，也不在脚本里重写一遍召回逻辑。

为什么必须在节点层扫：节点比裸仓储多做了两件事 —— LLM 关键词扩展、
多关键词结果合并去重。用户问「华北地区的销售总额」，模型会扩展出
「销售金额」「成交额」等；这些扩展词各自检索，结果并起来。
L1 用单个原始问句去测，看不到这个放大效应，扫出来的阈值会偏保守。

为什么不在脚本里重写一遍扩展和合并：那是把节点逻辑抄一份到评测脚本里，
抄的那份迟早和真实节点不一致，扫出来的数就没意义了。这里 import 真的
`recall_column`，通过 context 注入不同参数，跑的是线上同一份代码。

代价是关键词扩展每个阈值都要重调一次 LLM：
N 条样本 × T 个阈值次调用。22 条 × 4 个阈值约 88 次，几分钟。
这个代价换来的是「扫的就是线上真实行为」，值得。

用法：
    PYTHONPATH=. python eval/l2_threshold_scan.py
    PYTHONPATH=. python eval/l2_threshold_scan.py --thresholds 0.4,0.5,0.6,0.7
    PYTHONPATH=. python eval/l2_threshold_scan.py --limits 10,20,30
"""

import argparse
import asyncio
import sys
import types
from pathlib import Path

import yaml

# 脚本以 `python eval/l2_threshold_scan.py` 运行，sys.path[0] 是 eval/
# ruff: noqa: E402
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.nodes.recall_column import recall_column
from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.conf.app_config import RecallChannelConfig, RecallConfig, app_config
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository

QUESTION_FILE = PROJECT_ROOT / "eval" / "questions.yaml"


def load_cases() -> list[dict]:
    """从标注集取有金标字段的正样本

    负样本没有 gold_columns，不参与召回率计算。
    """
    questions = yaml.safe_load(QUESTION_FILE.read_text(encoding="utf-8"))
    return [
        question
        for question in questions
        if question.get("expect") == "answer" and question.get("gold_columns")
    ]


def build_runtime(column_threshold: float, column_limit: int) -> types.SimpleNamespace:
    """构造节点需要的 runtime 替身

    recall_column 只用到 runtime.stream_writer 和 runtime.context。
    不需要真的进 LangGraph 图，SimpleNamespace 就够。

    recall_config 覆盖三个通道：这里只扫字段召回，另外两个通道给和
    配置一致的值，避免节点在别的通道上读到 None。
    """
    base = app_config.recall
    override = RecallConfig(
        column=RecallChannelConfig(
            score_threshold=column_threshold, limit=column_limit
        ),
        metric=base.metric,
        table=base.table,
        value=base.value,
        rerank=base.rerank,
    )
    return types.SimpleNamespace(
        # writer 只接收进度事件，这里不需要，吞掉
        stream_writer=lambda event: None,
        context={
            "column_qdrant_repository": ColumnQdrantRepository(
                qdrant_client_manager.client
            ),
            "embedding_client": embedding_client_manager.client,
            "recall_config": override,
        },
    )


def score_case(gold_columns: list[str], actual_columns: list[str]) -> dict:
    """算单条样本的召回率和精度"""
    gold = set(gold_columns)
    actual = set(actual_columns)
    return {
        "recall": len(gold & actual) / len(gold) if gold else None,
        "precision": len(gold & actual) / len(actual) if actual else None,
        "candidate_count": len(actual),
        "missing": sorted(gold - actual),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="L2 节点层阈值扫描")
    parser.add_argument(
        "--thresholds", default="0.4,0.5,0.6,0.7", help="逗号分隔的阈值列表"
    )
    parser.add_argument("--limits", default="20", help="逗号分隔的 limit 列表")
    args = parser.parse_args()

    thresholds = [float(value) for value in args.thresholds.split(",")]
    limits = [int(value) for value in args.limits.split(",")]
    cases = load_cases()
    if not cases:
        print("标注集里没有带 gold_columns 的正样本")
        return

    qdrant_client_manager.init()
    embedding_client_manager.init()

    try:
        results = []
        for threshold in thresholds:
            for limit in limits:
                recalls, precisions, candidates = [], [], []
                # 用 asyncio.gather 并发跑同一批参数下的所有样本，
                # 每个样本要调一次 LLM，串行跑 22 条太慢
                tasks = []
                for case in cases:
                    runtime = build_runtime(threshold, limit)
                    state = {
                        "query": case["question"],
                        # 标注集没有独立的关键词字段，把问句本身当一个关键词。
                        # 节点随后会自己调 LLM 追加扩展词，这是节点层和
                        # L1 的本质差别。
                        "keywords": [case["question"]],
                        "retrieved_column_infos": [],
                    }
                    tasks.append(recall_column(state, runtime))

                for case, output in zip(cases, await asyncio.gather(*tasks)):
                    actual = [
                        column_info.id
                        for column_info, _score in output["retrieved_column_infos"]
                    ]
                    score = score_case(case["gold_columns"], actual)
                    if score["recall"] is not None:
                        recalls.append(score["recall"])
                    if score["precision"] is not None:
                        precisions.append(score["precision"])
                    candidates.append(score["candidate_count"])

                results.append(
                    {
                        "threshold": threshold,
                        "limit": limit,
                        "recall": sum(recalls) / len(recalls) if recalls else 0,
                        "precision": (
                            sum(precisions) / len(precisions) if precisions else 0
                        ),
                        "avg_candidates": (
                            sum(candidates) / len(candidates) if candidates else 0
                        ),
                    }
                )
    finally:
        await qdrant_client_manager.close()

    print(
        f"{'阈值':<8}{'limit':<8}{'字段召回率':<12}{'召回精度':<12}{'平均候选数':<12}"
    )
    print("-" * 52)
    for row in results:
        print(
            f"{row['threshold']:<8}{row['limit']:<8}"
            f"{row['recall'] * 100:<12.1f}{row['precision'] * 100:<12.1f}"
            f"{row['avg_candidates']:<12.1f}"
        )

    print()
    print("判读标准（清单第 46 项）：")
    print("  字段召回率 >= 0.9 且 平均候选数不撑爆 filter_table 的上下文")
    print("  两个约束有冲突：阈值降低，召回率涨，候选数也涨")
    print()
    print(
        f"当前配置：threshold={app_config.recall.column.score_threshold}, "
        f"limit={app_config.recall.column.limit}"
    )


if __name__ == "__main__":
    asyncio.run(main())
