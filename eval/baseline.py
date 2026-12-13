"""评测基线

第 49 项的门禁要和「上一版」比，所以需要一个存下来的基线。

基线必须和代码版本、配置版本绑定，否则会出现「上次好像是 0.88」这种
不可复现的对话。这里存三样：

- GitHub commit（短 hash）：代码版本。取不到就记 None，不阻断
- 配置 hash：meta_config.yaml 的 sha256 前 12 位。配置改了别名、sync、
  指标依赖字段都会影响召回，这类改动比代码改动隐蔽，必须能被识别
- 检索参数：threshold / limit。基线只在相同参数下可比

为什么不存完整的 L1 逐条结果：基线是判断「有没有退步」的锚点，
需要的是少数几个数字。存全量结果会让基线文件迅速膨胀，而且
逐条结果受模型关键词扩展波动影响，不适合做硬门禁。
"""

import hashlib
import json
import subprocess
from pathlib import Path

BASELINE_FILE = Path(__file__).parent / "baseline.json"

# 门禁阈值，来自第 49 项清单原文
RECALL_DROP_LIMIT = 0.03  # 字段召回率下降超过这个值就阻断
INTEGRITY_DROP_LIMIT = 0.0  # 自证式用例本应恒为 1.0，任何下降都阻断
CANDIDATE_GROWTH_LIMIT = 0.30  # 候选池平均大小上涨超过 30% 只告警


def git_commit() -> str | None:
    """取当前 commit 短 hash

    取不到不算错误：没有 git 的环境（打包产物、CI 浅克隆之外）也要能跑评测。
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            timeout=5,
        )
        return result.stdout.strip() or None
    except subprocess.SubprocessError, FileNotFoundError:
        return None


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def save(snapshot: dict) -> None:
    """写入基线

    snapshot 由调用方组装，至少包含 summary / config_hash / threshold / limit。
    这里补上 git commit，调用方不用关心版本信息的来源。
    """
    payload = {**snapshot, "commit": git_commit()}
    BASELINE_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load() -> dict | None:
    """读取基线，不存在返回 None"""
    if not BASELINE_FILE.exists():
        return None
    return json.loads(BASELINE_FILE.read_text(encoding="utf-8"))


def compare(current: dict, baseline: dict) -> dict:
    """对比当前结果和基线

    返回：
    - status: ok / warn / block
    - messages: 人类可读的差异说明
    - incomparable: 不可比的原因（参数或配置变了），此时不做判断

    「不可比」和「退步」要分开：配置改了导致召回率下降，可能是这次改动的
    预期结果，不能直接阻断；但也不能悄悄放过，要明确提示重新建立基线。
    """
    messages: list[str] = []

    # 参数不同就没有可比性。阈值 0.5 和 0.6 的召回率本就不一样
    same_params = baseline.get("threshold") == current.get(
        "threshold"
    ) and baseline.get("limit") == current.get("limit")
    same_config = baseline.get("config_hash") == current.get("config_hash")

    if not same_params:
        return {
            "status": "incomparable",
            "messages": [
                f"检索参数变了（基线 threshold={baseline.get('threshold')}, "
                f"limit={baseline.get('limit')}；当前 threshold={current.get('threshold')}, "
                f"limit={current.get('limit')}），无法直接比较，请重新建立基线"
            ],
        }

    if not same_config:
        # 配置变了不直接阻断，但要说明「这次的下降可能是配置改动的预期结果」
        messages.append(
            f"meta_config 变了（基线 {baseline.get('config_hash')}，当前 {current.get('config_hash')}），"
            "召回率的变化可能来自配置改动，请确认是否符合预期"
        )

    base_summary = baseline["summary"]
    cur_summary = current["summary"]
    status = "warn" if messages else "ok"

    # 自证式用例：本应恒为 1.0，任何下降都说明写入/读取链路坏了
    for key in ("integrity_name", "integrity_alias", "integrity_sample"):
        before, after = base_summary.get(key), cur_summary.get(key)
        if before is None or after is None:
            continue
        if after < before - INTEGRITY_DROP_LIMIT:
            messages.append(
                f"{key} 从 {before:.3f} 降到 {after:.3f}，写入/读取链路可能有问题"
            )
            status = "block"

    # 真召回率
    before = base_summary.get("recall_handwritten")
    after = cur_summary.get("recall_handwritten")
    if before is not None and after is not None:
        drop = before - after
        if drop > RECALL_DROP_LIMIT:
            messages.append(
                f"真召回率从 {before:.1%} 降到 {after:.1%}（下降 {drop:.1%}，"
                f"阈值 {RECALL_DROP_LIMIT:.0%}）"
            )
            # 配置没变还大幅下降 = 真回归，阻断。
            # 配置变了的话，下降可能是这次配置改动的预期结果，只告警。
            status = "warn" if same_config is False else "block"
        elif drop > 0:
            messages.append(
                f"真召回率小幅下降 {drop:.1%}（{before:.1%} → {after:.1%}）"
            )
            if status == "ok":
                status = "warn"

    # 候选池膨胀：召回涨了但候选池也跟着涨，filter_table 负担变重
    before = base_summary.get("avg_fields")
    after = cur_summary.get("avg_fields")
    if before and after:
        growth = (after - before) / before
        if growth > CANDIDATE_GROWTH_LIMIT:
            messages.append(
                f"平均候选字段数从 {before:.1f} 涨到 {after:.1f}（+{growth:.0%}，"
                f"上限 {CANDIDATE_GROWTH_LIMIT:.0%}），可能是噪声变多"
            )
            if status == "ok":
                status = "warn"

    return {"status": status, "messages": messages}
