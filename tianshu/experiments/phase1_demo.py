"""Phase 1 端到端 demo：从生辰到神经网络输出。

pipeline:
    1) BirthSpec -> Chart（calculator.py，不依赖 .md）
    2) Chart -> ChartGraph（graph_encoder.py）
    3) [Chart, ChartGraph] -> TianShuBatch（collate.py）
    4) TianShuBatch -> model forward（TianShuModel）
    5) 解释输出：每个 domain 的 logits + 节点隐状态 + 梯度可视化
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tianshu.models import (
    TianShuConfig,
    TianShuModel,
    collate_charts,
)
from tianshu.priors import encode_graph
from tianshu.ziwei import BirthSpec, compute_chart, parse_wenmo_md

REPO_ROOT = Path(__file__).parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw"

DOMAIN_NAMES = [
    "子宫", "丑宫", "寅宫", "卯宫", "辰宫", "巳宫",
    "午宫", "未宫", "申宫", "酉宫", "戌宫", "亥宫",
]


def main() -> None:
    print("=" * 70)
    print(" Phase 1 Demo: BirthSpec -> Chart -> Graph -> Tensor -> Model ")
    print("=" * 70)

    # ---------- 1) 从生辰直接算盘（方案 A） ----------
    print("\n[1] 从生辰算盘（compute_chart）")
    yan_spec = BirthSpec(
        year_stem="癸", year_branch="未",
        lunar_month=4, lunar_day=30, hour_branch="寅",
        gender="男",
    )
    fang_spec = BirthSpec(
        year_stem="壬", year_branch="午",
        lunar_month=6, lunar_day=18, hour_branch="子",
        gender="女",
    )
    yan = compute_chart(yan_spec, subject_id="yan", birth_year_gregorian=2003)
    fang = compute_chart(fang_spec, subject_id="fang", birth_year_gregorian=2002)
    print(f"   yan 命宫: {yan.palaces[list(yan.palaces)[0]].name.value if False else '命宫'}"
          f"[{yan.palace_by_name('命宫').ganzhi}] 主星={[s.name for s in yan.palace_by_name('命宫').main_stars]}")
    print(f"   fang 命宫: 命宫[{fang.palace_by_name('命宫').ganzhi}] 主星={[s.name for s in fang.palace_by_name('命宫').main_stars]}")

    # ---------- 2) 与从 .md 解析的版本比对 ----------
    print("\n[2] 对比：从 .md 解析的 chart vs compute_chart 结果")
    yan_md = parse_wenmo_md(DATA_DIR / "yan.md", subject_id="yan-md")
    for pname in ["命宫", "夫妻宫", "福德宫", "官禄宫"]:
        md_stars = {s.name for s in yan_md.palace_by_name(pname).main_stars}
        calc_stars = {s.name for s in yan.palace_by_name(pname).main_stars}
        match = "✓" if md_stars == calc_stars else "✗"
        print(f"   {pname}: md={md_stars} vs calc={calc_stars} {match}")

    # ---------- 3) 编码为图 ----------
    print("\n[3] 编码为图（encode_graph）")
    gy = encode_graph(yan)
    gf = encode_graph(fang)
    print(f"   yan.node_features: {gy.node_features.shape}, edges: {gy.num_edges}")
    print(f"   fang.node_features: {gf.node_features.shape}, edges: {gf.num_edges}")

    # ---------- 4) 前向 ----------
    print("\n[4] 前向：TianShuModel forward")
    cfg = TianShuConfig(
        star_dim=32,
        palace_hidden=64,
        gnn_hidden=128,
        gnn_layers=2,
        gnn_heads=4,
        labels_per_domain=8,
    )
    model = TianShuModel(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型参数量: {n_params:,}")

    batch = collate_charts([yan, fang], [gy, gf], device="cpu")
    with torch.no_grad():
        out = model(batch)

    # 取 node_h 做余弦相似度
    node_h = out["node_h"]  # (2, 12, H)
    # 对比 yan vs fang 的 12 宫 hidden 余弦
    yan_vec = node_h[0].mean(dim=0)
    fang_vec = node_h[1].mean(dim=0)
    cos = torch.nn.functional.cosine_similarity(yan_vec, fang_vec, dim=0).item()
    print(f"   cos(yan_mean_hidden, fang_mean_hidden) = {cos:.4f}  (未训练)")

    # 12 domain logits 的范围（看模型是否有退化）
    all_logits = torch.stack([out[f"domain_{d}"] for d in range(12)], dim=1)  # (B, 12, L)
    print(f"   logits shape: {all_logits.shape}  range=[{all_logits.min().item():.3f}, {all_logits.max().item():.3f}]")

    # ---------- 5) 反向 ----------
    print("\n[5] 反向：假标签做一次 backward（健康检查）")
    model.train()
    out = model(batch)
    loss = torch.tensor(0.0)
    for d in range(12):
        logits = out[f"domain_{d}"]
        y = torch.zeros_like(logits)
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    grad_norms = {
        name: float(p.grad.abs().mean())
        for name, p in model.named_parameters() if p.grad is not None
    }
    print(f"   loss = {loss.item():.4f}")
    print(f"   非零梯度参数数: {sum(1 for v in grad_norms.values() if v > 0)}/{len(grad_norms)}")

    # ---------- 6) 可视化 attention（简易） ----------
    print("\n[6] 星嵌入 prototype 相似度矩阵")
    from tianshu.ziwei.constants import MAIN_STARS
    star_vecs = model.star_emb.main_star_emb.weight.detach()  # (14, dim)
    star_norm = torch.nn.functional.normalize(star_vecs, dim=-1)
    sim = (star_norm @ star_norm.T).numpy()  # (14, 14)
    # 打印几个有意思的对比
    pairs = [("紫微", "天府"), ("紫微", "武曲"), ("贪狼", "廉贞"), ("七杀", "破军"), ("太阳", "太阴")]
    for a, b in pairs:
        ia, ib = MAIN_STARS.index(a), MAIN_STARS.index(b)
        print(f"   cos({a}, {b}) = {sim[ia, ib]:.3f}  （未训练前纯随机初始化）")

    print("\n" + "=" * 70)
    print(" ✓ Phase 1 pipeline 全流程打通。下一步：")
    print("   - 扩充断言库 → 用真实事件标注做监督训练")
    print("   - 实现 experiments/train.py 训练循环")
    print("   - 加 FT-Transformer / MLP baseline 做对照实验")
    print("=" * 70)


if __name__ == "__main__":
    main()
