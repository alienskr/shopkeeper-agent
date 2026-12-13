"""失败样本抽取

第 50 项的回流闭环第一段：从日志里找出「答错了」的请求，整理成待确认的
标注条目。人工确认后再追加到 eval/questions.yaml。

为什么先做这一段，不做「加了之后自动跑评测」：清单原文说得很直接——
前者靠人工、成本极低，后者才需要自动化。先把失败样本能捞出来这件事跑通。

用到的三类日志行（见 app/agent/eval_trace.py）：

    [request] query=...
    [sql] stage=generate text=...
    [outcome] success=0 degraded=0 reason=...

判定「失败」根据 [outcome] success=0，不靠「有没有 [exec] rows=」去猜。
后者会漏掉降级、审计拒绝、重试耗尽这些不产生 rows 的路径。

用法：
    python eval/extract_failures.py logs/app.log
    python eval/extract_failures.py logs/app.log --include-degraded
    python eval/extract_failures.py logs/app.log --out eval/pending.yaml
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import yaml

# 采集行的固定前缀。format 见 eval_trace.py：以 `[标签]` 开头
TRACE = re.compile(r"\[(request|sql|outcome)\] (.*)")
REQUEST_ID = re.compile(r"request_id - (\S+?)\s*\|")

# 已知的键名。值里可能有空格（SQL、失败原因、用户问题都可能带空格），
# 所以不能简单用 \S+ 取值。这里按「下一个已知键=」来切分，
# 每个值一直读到下一个 `键名=` 之前。
KNOWN_KEYS = ("query", "stage", "text", "success", "degraded", "reason")
KEY_SPLIT = re.compile(
    r"\b("
    + "|".join(KNOWN_KEYS)
    + r")=(.*?)(?=\s+(?:"
    + "|".join(KNOWN_KEYS)
    + r")=|$)"
)


def parse_kv(payload: str) -> dict[str, str]:
    """解析 kv 片段，值允许包含空格

    用已知键名反向切分，而不是按「等号后到空白」取值：后者在
    `text=SELECT SUM(...) FROM ...` 上会只取到 `SELECT`。
    """
    return {key: value.strip() for key, value in KEY_SPLIT.findall(payload)}


def parse_log(path: Path) -> list[dict]:
    """按 request_id 聚合成一次请求的完整档案

    同一个 request_id 会有多行：一条 request、可能多条 sql（generate + correct 若干次）、
    一条 outcome。这里按出现顺序收拢，sql 保留最后一次——最终执行的才是要复盘的。

    **遇到重复的 [request] 会开一条新记录**，不复用旧的。
    脚本方式跑评测时所有请求共用 request_id=1，如果把同 id 的行都合到一条，
    28 次请求会变成 1 条，抽取结果完全不可信。一次请求只有一个原始问题，
    所以第二条 [request] 就标志着新请求开始。

    前提是同一个 request_id 下的行是连续写入的：`[request]` 之后的
    `[sql]` / `[outcome]` 都属于这次请求。脚本方式是串行执行，这个前提成立；
    线上每个请求有独立 uuid，不存在共用问题。并发写同一个 id 才会错配，
    而这种情况本身就不该出现。

    这样处理也影响复用检测：返回的列表长度就是真实请求数，
    request_id 重复的情况能从这里看出来。
    """
    records: list[dict] = []
    current_by_id: dict[str, dict] = {}

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = TRACE.search(line)
        if not match:
            continue

        tag, payload = match.group(1), match.group(2)
        request_match = REQUEST_ID.search(line)
        request_id = request_match.group(1) if request_match else "unknown"
        kv = parse_kv(payload)

        # 每条 [request] 开一条新记录，后面的 sql / outcome 挂到它上面
        if tag == "request" or request_id not in current_by_id:
            record = {
                "request_id": request_id,
                "query": "",
                "sql": "",
                "sql_stage": "",
                "success": None,
                "degraded": False,
                "reason": "",
            }
            records.append(record)
            current_by_id[request_id] = record

        record = current_by_id[request_id]

        if tag == "request":
            record["query"] = kv.get("query", "")
        elif tag == "sql":
            record["sql"] = kv.get("text", "")
            record["sql_stage"] = kv.get("stage", "")
        elif tag == "outcome":
            record["success"] = kv.get("success") == "1"
            record["degraded"] = kv.get("degraded") == "1"
            reason = kv.get("reason", "-")
            record["reason"] = "" if reason == "-" else reason

    return records


def select_failures(records: list[dict], include_degraded: bool) -> list[dict]:
    """挑出要回流的请求

    两类：
    - 明确失败：success=False
    - 降级：success=True 但 degraded=True。用户拿到了结果，但结果是在
      残缺上下文里生成的，可能错。这类最危险 —— 用户不会报错
    """
    selected = []
    for record in records:
        # 没有 outcome 的请求是日志被截断或进程中断，无法判断成败，跳过
        if record["success"] is None:
            continue
        # 没有 query 的没法变成标注样本
        if not record["query"]:
            continue
        if record["success"] is False or (include_degraded and record["degraded"]):
            selected.append(record)
    return selected


def dedupe_by_query(records: list[dict]) -> tuple[list[dict], Counter]:
    """按 query 文本去重，保留首次出现的那条

    同一个问题被问多次、每次都答错，说明这是个稳定的缺陷，不是偶发。
    返回去重后的列表和每个问题的出现次数，次数高的优先处理。

    不做语义聚类：同义问法的归并在人工确认阶段做，脚本只负责把
    「完全相同的问法」合并，避免待确认列表被重复项塞满。
    """
    counts: Counter = Counter(record["query"] for record in records)
    seen: set[str] = set()
    unique: list[dict] = []
    for record in records:
        if record["query"] in seen:
            continue
        seen.add(record["query"])
        unique.append(record)
    return unique, counts


def to_entry(record: dict, count: int) -> dict:
    """生成待确认的标注条目

    只填日志能确定的部分，人工要补的是 gold_columns / gold_result。
    question 和 gold_sql 先给出来当参考，人工确认时可以直接改。

    id 用 f + 序号的形式，和 questions.yaml 里的 q/n 前缀区分开，
    一眼能看出这条是回流进来的。
    """
    return {
        "question": record["query"],
        "expect": "answer",
        "difficulty": "multi",  # 占位，人工确认时改
        "stage": "metric",  # 占位
        "ref_hits": count,  # 出现次数，越高越该优先补
        "ref_failure": record["reason"] or "未知",
        "ref_sql": record["sql"],
        "gold_tables": [],
        "gold_columns": [],
        "gold_sql": "",
        "gold_result": [],
    }


def warn_request_id_reuse(records: list[dict]) -> None:
    """提醒 request_id 被多个请求复用

    脚本方式跑评测（eval/run.py、graph.py 的 __main__）不走 HTTP 中间件，
    request_id_ctx_var 保持默认值，日志里所有请求都是 `request_id - 1`。
    这种情况下抽取脚本会把多个请求合成一条，统计不可信。

    不能只看 "unknown"：默认值是 1，不是 unknown。
    这里用「同一个 request_id 出现了多条 [request] 行」来判断复用 ——
    一次请求只该有一个原始问题。
    """
    counts: dict[str, int] = {}
    for record in records:
        if record["query"]:
            counts[record["request_id"]] = counts.get(record["request_id"], 0) + 1

    reused = {rid: n for rid, n in counts.items() if n > 1}
    if not reused:
        return

    print(
        f"⚠ {len(reused)} 个 request_id 被多个请求复用（{reused}）。"
        "已按 [request] 行拆开，但无法保证 sql/outcome 挂到正确的请求上。"
    )
    print("  脚本方式跑出的日志（eval/run.py、graph.py __main__）不走 HTTP 中间件，")
    print("  request_id 保持默认值。线上服务每个请求有独立 uuid，不受影响。")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="从日志抽取失败样本")
    parser.add_argument("log", help="日志文件路径")
    parser.add_argument(
        "--include-degraded",
        action="store_true",
        help="把降级请求也算作失败（success=1 但 degraded=1）",
    )
    parser.add_argument("--out", help="把待确认条目写入 YAML")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"日志文件不存在：{log_path}")
        return

    records = parse_log(log_path)
    if not records:
        print("没有找到 [request] / [outcome] 采集行。确认日志里有没有这些标签，")
        print("以及采集点是否已经接进链路（第 50 项）。")
        return

    warn_request_id_reuse(records)

    failures = select_failures(records, args.include_degraded)
    if not failures:
        print(f"扫了 {len(records)} 次请求，没有找到失败样本。")
        return

    unique, counts = dedupe_by_query(failures)

    print(
        f"总请求 {len(records)} 次，失败/降级 {len(failures)} 次，"
        f"去重后 {len(unique)} 个不同问题"
    )
    print()
    print(f"{'次数':<6}{'原因':<30}问题")
    print("-" * 90)
    for record in sorted(unique, key=lambda r: -counts[r["query"]]):
        reason = (record["reason"] or "-")[:28]
        print(f"{counts[record['query']]:<6}{reason:<30}{record['query']}")

    if args.out:
        entries = [to_entry(record, counts[record["query"]]) for record in unique]
        Path(args.out).write_text(
            "# 从日志抽取的待确认样本。补全 gold_* 字段后手动合并到 questions.yaml，\n"
            "# 然后把 ref_* 三个参考字段删掉 —— 它们是给人工确认用的，评测不需要。\n"
            + yaml.dump(entries, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        print()
        print(f"待确认条目已写入 {args.out}")
    else:
        print()
        print("加 --out 可以把这些整理成 YAML，补全 gold_* 后合并进 questions.yaml")


if __name__ == "__main__":
    main()
