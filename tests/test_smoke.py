"""Smoke tests for montage-eval."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from montage_eval import core  # noqa: E402


def test_synthetic_run(tmp_path):
    env_archive = ROOT / "data" / "archive"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py")], check=True)
    env = {
        "MONTAGE_ARCHIVE": str(env_archive),
        "MONTAGE_OUT": str(tmp_path),
        "PYTHONPATH": str(ROOT),
    }
    import os
    e = os.environ.copy(); e.update(env)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py")], check=True, env=e)
    data = json.loads((tmp_path / "montage_results.json").read_text(encoding="utf-8"))
    assert data["n"] > 0
    assert "last" in data["results"]
    assert "oracle" in data["results"]


def _unique_past(n: int = 40) -> list[str]:
    """每条消息带唯一标记，任意 15 字窗口都能唯一标识某一条消息。"""
    out = []
    for i in range(n):
        parts, total, j = [], 0, 0
        while total < 220:
            unit = f"[{i:02d}.{j:02d}]内容片段"
            parts.append(unit)
            total += len(unit)
            j += 1
        out.append("".join(parts))
    return out


def test_keep_uniform_samples_evenly_and_covers_both_ends():
    past = _unique_past()
    mem = core.keep_uniform(past, budget=core.BUDGET)
    sel = [i for i, m in enumerate(past) if m in mem]
    assert len(sel) >= 2
    assert sel[0] == 0, "应覆盖第一条消息"
    assert sel[-1] == len(past) - 1, "应覆盖最后一条消息"
    assert sel != list(range(len(sel))), "不应是连续头部"
    gaps = [b - a for a, b in zip(sel, sel[1:])]
    assert max(gaps) - min(gaps) <= 1, "相邻间隔应等距"
    assert len(mem) <= core.BUDGET


def test_hit_counts_twelve_of_fifteen_window():
    probe = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"
    assert core.hit(probe, probe) is True
    # 15 字窗口命中 12 字即算
    assert core.hit(probe[:12] + "XYZ", probe) is True
    # 只命中 11 字不算
    assert core.hit(probe[:11] + "XYZ", probe) is False
