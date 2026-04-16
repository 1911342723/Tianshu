"""Phase 0 端到端演示：
  1. 加载两个真实命盘（颜、方）
  2. 打印 schema 摘要
  3. 对每个命盘运行所有已注册断言
  4. 演示扁平向量编码 + 余弦相似度（兼容性/相似度的第一手量化）
  5. 演示基底率框架（N=2 只是示范，真实研究需要 N>=200）
"""
from __future__ import annotations

import sys
from pathlib import Path

# 让脚本直接 `python experiments/phase0_demo.py` 可运行
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from tianshu.ziwei import parse_wenmo_md
from tianshu.assertions import all_assertions, evaluate_all
from tianshu.priors import encode_flat, FLAT_FEATURE_NAMES
from tianshu.evaluation import assertion_vs_event


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main() -> None:
    # ----- 1. 加载两个命盘 -----
    section("1. Load Charts")
    data_dir = ROOT / "data" / "raw"
    yan = parse_wenmo_md(data_dir / "yan.md", subject_id="yan")
    fang = parse_wenmo_md(data_dir / "fang.md", subject_id="fang")
    print(yan.summary())
    print()
    print(fang.summary())

    # ----- 2. 大限流年抽查 -----
    section("2. Major Periods (sanity check)")
    for ch in (yan, fang):
        print(f"\n[{ch.subject_id}] major periods: {len(ch.major_periods)} found")
        for mp in ch.major_periods[:2]:
            print(
                f"  第{mp.index}大限 [{mp.palace_ganzhi}] "
                f"{mp.start_year}-{mp.end_year} "
                f"({mp.start_age_xu}-{mp.end_age_xu} 虚岁) "
                f"flows={len(mp.flows)} sihua={mp.sihua}"
            )

    # ----- 3. 断言评估 -----
    section("3. Assertion Evaluation")
    assertions = all_assertions()
    print(f"  已注册断言: {len(assertions)} 条\n")
    for ch in (yan, fang):
        print(f"-- {ch.subject_id} --")
        hits = evaluate_all(ch)
        triggered = [h for h in hits if h.triggered]
        print(f"  触发条目: {len(triggered)} / {len(hits)}")
        for h in triggered:
            a = next(a for a in assertions if a.id == h.assertion_id)
            print(
                f"    ✓ [{h.domain.value:>12}] "
                f"{a.description}  ({a.school}, {a.polarity.value})"
            )

    # ----- 4. 扁平编码 -----
    section("4. Flat Vector Encoding")
    vy = encode_flat(yan)
    vf = encode_flat(fang)
    print(f"  特征维度: {len(FLAT_FEATURE_NAMES)}")
    print(f"  颜 向量 non-zero: {int((vy != 0).sum())}")
    print(f"  方 向量 non-zero: {int((vf != 0).sum())}")
    # 余弦相似度
    cos = float(vy @ vf / (np.linalg.norm(vy) * np.linalg.norm(vf) + 1e-9))
    print(f"  cos(颜, 方) = {cos:.4f}  ← 合盘相似度的第一手量化")

    # 前 10 个两人共同 non-zero 的特征
    both_nz = np.where((vy > 0) & (vf > 0))[0]
    if len(both_nz):
        print("\n  共同非零特征（前 10）:")
        for idx in both_nz[:10]:
            print(f"    {FLAT_FEATURE_NAMES[idx]:35}  颜={vy[idx]:.0f} 方={vf[idx]:.0f}")

    # ----- 5. 基底率框架演示（N=2 仅示范管线） -----
    section("5. Base-Rate Pipeline (demo with N=2, not statistical)")
    # 假设事件：两人都有"口舌/感情波折"
    # 真实研究需要 N >= 几百
    demo_event = [True, False]  # 颜 True, 方 False（仅示意）
    # 用"命宫巨门化权"作为测试条件
    cond = lambda c: any(
        s.name == "巨门" and any(sh.type.value == "权" for sh in s.sihua)
        for s in c.palaces[
            __import__("tianshu.ziwei.schema", fromlist=["PalaceName"]).PalaceName("命宫")
        ].all_stars
    )
    tbl = assertion_vs_event([yan, fang], cond, demo_event)
    print(f"  2x2: a={tbl.a} b={tbl.b} c={tbl.c} d={tbl.d}")
    print(f"  命中率={tbl.hit_rate:.3f}  基底率={tbl.base_rate:.3f}  OR={tbl.odds_ratio}")
    print(f"  p (Fisher exact, 两侧) = {tbl.fisher_p():.4f}")
    print("\n  ⚠ 仅管道演示——真正研究需要 N >= 200，且事件标签来自独立可验证源。")

    section("Phase 0 Demo Complete")
    print("  ✓ parser works")
    print("  ✓ schema works")
    print("  ✓ assertions framework works")
    print("  ✓ flat encoder works")
    print("  ✓ base-rate framework works")
    print("\n  Next steps (Phase 1):")
    print("   - 扩充断言库到 100+ 条")
    print("   - 用 CFPS/UKBiobank 数据集建立真实事件标签")
    print("   - 实现 graph_encoder（12 宫 GAT）")
    print("   - 跑 RQ1 第一轮实证研究")


if __name__ == "__main__":
    main()
