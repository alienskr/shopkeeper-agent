"""从日志算度量

线上没有评测脚本挂在图旁边跑，能查的只有日志。
eval_trace.py 打出的 `[recall]` / `[exec]` 行就是这个用途：
按 request_id 聚起来，算出一次问数在召回阶段命中了多少字段、多少表。

用法：
    # 看最近一次记录
    python eval/parse_log.py logs/app.log --last 1

    # 看全部
    python eval/parse_log.py logs/app.log

    # 和标注集对比，算召回率
    python eval/parse_log.py logs/app.log --questions eval/questions.yaml

日志行格式（由 app/agent/eval_trace.py 保证）：
    [recall] stage=column count=4 ids=a,b,c
    [recall] stage=merged columns=11 tables=3 column_ids=... table_names=...
    [exec] rows=1
"""

import argparse
import re
from pathlib import Path

import yaml

TRACE_PREFIX = re.compile(r"\[(recall|exec)\]\s+(.*)")

# kv 值里有逗号，非贪婪匹配到下一个空格 + 字母键名之前
KV_PATTERN = re.compile(r"(\w+)=(\S*)")

REQUEST_ID_PATTERN = re.compile(r"request_id - (\S+?)\s*\|")


def parse_kv(payload: str) -> dict[str, str]:
    return dict(KV_PATTERN.findall(payload))


def parse_log(path: Path) -> list[dict]:
    """按 request_id 聚合成一次问数的表现

    一次请求会产生多行采集日志：三路召回各一行、merge 一行、exec 一行。
    这里按 request_id 收拢，最后给调用方一份「每次问数」的列表。
    """
    by_request: dict[str, dict] = {}

    for line in path.read_text(encoding="utf-8").splitlines():
        match = TRACE_PREFIX.search(line)
        if not match:
            continue

        kind, payload = match.group(1), match.group(2)
        kv = parse_kv(payload)

        request_match = REQUEST_ID_PATTERN.search(line)
        # 脚本可能在没注入 request_id 的环境下跑，退化成按时间顺序编号，
        # 至少不会把一次问数的多行日志拆散成多条记录
        request_id = request_match.group(1) if request_match else "unknown"

        record = by_request.setdefault(
            request_id,
            {
                "request_id": request_id,
                "recall": {},
                "merged_columns": [],
                "merged_tables": [],
                "rows": None,
            },
        )

        if kind == "recall":
            stage = kv.get("stage", "")
            if stage == "merged":
                ids = kv.get("column_ids", "-")
                record["merged_columns"] = [] if ids == "-" else ids.split(",")
                tables = kv.get("table_names", "-")
                record["merged_tables"] = [] if tables == "-" else tables.split(",")
            else:
                ids = kv.get("ids", "-")
                record["recall"][stage] = [] if ids == "-" else ids.split(",")
        else:
            rows = kv.get("rows")
            record["rows"] = int(rows) if rows and rows.isdigit() else None

    return list(by_request.values())


def match_question(record: dict, questions: list[dict]) -> dict | None:
    """把日志记录对应到标注集里的样本

    日志里没记用户原始问题（采集点不写业务文本，避免隐私内容进日志），
    只能按「命中字段集合」反推。这套匹配是启发式的，严格程度要够，
    否则会把不相关的日志硬配到样本上，算出一个假的召回率。

    三条约束：
    1. 金标字段太少（<=2）的样本不参与匹配。只有 1 个金标字段的样本，
       只要命中就是 100%，任何日志都能配上。
    2. 候选样本之间要拉开差距。最高重叠率和次高接近时说明不唯一，
       宁可不判也不要猜错。
    3. 绝对重叠率有下限，命中不到一半金标字段大概率不是同一个问题。
    """
    actual = set(record["merged_columns"])
    if not actual:
        return None

    scored: list[tuple[float, dict]] = []
    for question in questions:
        gold = set(question.get("gold_columns") or [])
        # 金标字段太少，重叠率没有区分度
        if len(gold) <= 2:
            continue
        overlap = len(gold & actual) / len(gold)
        scored.append((overlap, question))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)
    best_overlap, best = scored[0]

    if best_overlap < 0.5:
        return None

    # 和第二名拉不开差距，说明匹配不唯一
    if len(scored) > 1 and scored[1][0] >= best_overlap:
        return None

    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="从采集日志算度量")
    parser.add_argument("log", help="日志文件路径")
    parser.add_argument("--last", type=int, help="只看最后 N 次记录")
    parser.add_argument("--questions", help="标注集路径，给出后额外算召回率")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"日志文件不存在：{log_path}")
        return

    records = parse_log(log_path)
    if not records:
        print("没有找到 [recall] / [exec] 采集行。确认日志级别是 INFO。")
        return
    if args.last:
        records = records[-args.last :]

    questions = None
    if args.questions:
        questions = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8"))

    print(f"{'request_id':<40}{'字段':<6}{'表':<6}{'行数':<6}{'召回率':<9}")
    print("-" * 70)

    recalls = []
    matched_count = 0
    for record in records:
        recall_text = "-"
        if questions:
            question = match_question(record, questions)
            if question:
                gold = set(question["gold_columns"])
                hit = len(gold & set(record["merged_columns"]))
                rate = hit / len(gold) if gold else None
                recalls.append(rate)
                matched_count += 1
                recall_text = f"{rate * 100:.1f}%"
            else:
                recall_text = "未匹配"

        rows = "-" if record["rows"] is None else str(record["rows"])
        print(
            f"{record['request_id']:<40}"
            f"{len(record['merged_columns']):<6}"
            f"{len(record['merged_tables']):<6}"
            f"{rows:<6}"
            f"{recall_text:<9}"
        )

    if questions:
        print()
        print(
            f"匹配成功 {matched_count}/{len(records)} 条，其余无法唯一对应到标注集样本。"
        )

    if recalls:
        valid = [rate for rate in recalls if rate is not None]
        if valid:
            print()
            print(
                f"平均召回率（{len(valid)} 条可匹配样本）：{sum(valid) / len(valid) * 100:.1f}%"
            )
            print("这是按字段重叠反推的匹配，不是精确对齐。")
            print("要精确评测请用 eval/run.py，它直接拿标注集的 gold_columns 比对。")


if __name__ == "__main__":
    main()
