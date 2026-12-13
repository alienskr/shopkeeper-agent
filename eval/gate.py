"""评测门禁

跑 L1，和基线比，退步就返回非 0。挂在 pre-commit 上，也可以手动跑。

用法：
    PYTHONPATH=. python eval/gate.py            # 跑门禁
    PYTHONPATH=. python eval/gate.py --update   # 把当前结果存成新基线

为什么只跑 L1：L1 秒级、不调 LLM、可复现。L3 要 8 分钟且有随机性，
不适合做每次提交的门禁。L3 的基线靠手动跑 run.py 记录。

依赖不可达时的处理：L1 需要 Qdrant 和 embedding 服务。开发者本地没起
Docker 时，这里跳过并警告，不阻断提交。跳过是有代价的——门禁在那种情况下
形同虚设，但总比每次都报错、然后被 --no-verify 绕过要好。
"""

import argparse
import asyncio
import socket
import sys
from pathlib import Path

# 脚本以 `python eval/gate.py` 运行，sys.path[0] 是 eval/
# ruff: noqa: E402
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval import baseline
from eval.l1_run import CONFIG_PATH, collect_records, config_hash, summarize

# 门禁只跑字段和指标用例：取值用例要连 MySQL 数仓，
# 而数仓数据变动和代码质量无关，不该阻断提交
GATE_KINDS = ["column", "metric"]

# L1 依赖的两个服务。Qdrant 提供向量，embedding 提供查询向量。
# 用 TCP 探活而不是调用客户端 init：init 会等 embedding 服务就绪（最长 90 秒），
# 而 collect_records 里还会 init 一次，重复探测既慢又刷两遍日志。
REQUIRED_PORTS = [("localhost", 6333, "Qdrant"), ("localhost", 8081, "embedding")]


def services_reachable() -> tuple[bool, str]:
    """只检查依赖服务端口是否可连，不做业务初始化"""
    for host, port, name in REQUIRED_PORTS:
        try:
            with socket.create_connection((host, port), timeout=3):
                pass
        except OSError as e:
            return False, f"{name}（{host}:{port}）不可达：{e}"
    return True, ""


async def run_gate(update: bool) -> int:
    reachable, reason = services_reachable()
    if not reachable:
        print("⚠ 门禁跳过：Qdrant 或 embedding 服务不可达")
        print(f"  原因：{reason}")
        print("  启动依赖后重跑：cd docker && docker compose up -d qdrant embedding")
        # 跳过不阻断。门禁失效的风险由提交者承担，但比强迫每次提交都起服务好
        return 0

    try:
        records = await collect_records(
            kinds=GATE_KINDS,
            threshold=0.5,  # 和 conf/app_config.yaml 的 recall.column 保持一致
            limit=20,
            include_samples=False,
        )
    except Exception as e:  # noqa: BLE001 - 评测过程中的异常统一转成阻断
        print(f"✗ 门禁失败：评测执行异常 {type(e).__name__}: {e}")
        return 1

    if not records:
        print("✗ 门禁失败：没有生成任何用例")
        return 1

    summary = summarize(records)
    current = {
        "summary": summary,
        "config_hash": config_hash(CONFIG_PATH),
        "threshold": 0.5,
        "limit": 20,
    }

    if update:
        baseline.save(current)
        print(f"✓ 基线已更新（commit={baseline.git_commit()}）")
        print(
            f"  真召回率 {summary['recall_handwritten']:.1%}，"
            f"平均候选 {summary['avg_fields']:.1f} 个字段"
        )
        return 0

    saved = baseline.load()
    if saved is None:
        print("⚠ 没有基线文件，先把当前结果存为基线：")
        print("  PYTHONPATH=. python eval/gate.py --update")
        return 0

    result = baseline.compare(current, saved)
    status = result["status"]

    print()
    print(
        f"当前：真召回率 {summary['recall_handwritten']:.1%}，"
        f"平均候选 {summary['avg_fields']:.1f} 个字段"
    )
    base_summary = saved["summary"]
    print(
        f"基线：真召回率 {base_summary['recall_handwritten']:.1%}，"
        f"平均候选 {base_summary['avg_fields']:.1f} 个字段"
        f"（commit={saved.get('commit')}）"
    )
    print()

    if status == "incomparable":
        for message in result["messages"]:
            print(f"⚠ {message}")
        print()
        print("重新建立基线：PYTHONPATH=. python eval/gate.py --update")
        return 0

    if not result["messages"]:
        print("✓ 门禁通过，指标无退步")
        return 0

    for message in result["messages"]:
        mark = "✗" if status == "block" else "⚠"
        print(f"{mark} {message}")

    if status == "block":
        print()
        print("门禁阻断。如果这次退步是预期的（比如调整了召回策略），")
        print("确认后更新基线：PYTHONPATH=. python eval/gate.py --update")
        return 1

    print()
    print("门禁告警，不阻断。确认后可以更新基线。")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="评测门禁")
    parser.add_argument("--update", action="store_true", help="把当前结果存为新基线")
    args = parser.parse_args()

    sys.exit(asyncio.run(run_gate(args.update)))


if __name__ == "__main__":
    main()
