"""Phase 2 合成数据三路对比实验。

目的：回答"图结构先验是否有用"——用 12 条隐藏规则生成 N 个命盘，
对比三种模型在验证集的表现：

  1. TianShuModel（GAT + 图先验）    ——— 我们的主角
  2. FTTransformer（纯 Transformer）  ——— 去掉图先验
  3. FlatMLP（扁平向量 + MLP）        ——— baseline，连宫结构都没有

预期：GAT ≥ FT-Trans ≥ MLP，且差距随规则复杂度增大。
"""
from __future__ import annotations

import time

import torch

import numpy as np

from tianshu.data import DEFAULT_RULES, generate_dataset
from tianshu.models import (
    FlatMLP,
    FTTransformer,
    FTTransformerConfig,
    TianShuConfig,
    TianShuModel,
)
from tianshu.priors.flat_encoder import FLAT_DIM
from tianshu.training import ChartDataset, TrainConfig, train_model, evaluate_model
from tianshu.ziwei.schema import PalaceName


def build_gat() -> TianShuModel:
    return TianShuModel(TianShuConfig(
        star_dim=32, palace_hidden=64, gnn_hidden=128,
        gnn_layers=2, gnn_heads=4,
        labels_per_domain=8, dropout=0.1,
    ))


def build_ft() -> FTTransformer:
    return FTTransformer(FTTransformerConfig(
        star_dim=32, palace_hidden=64, trans_hidden=128,
        trans_layers=2, trans_heads=4,
        labels_per_domain=8, dropout=0.1,
    ))


def build_mlp() -> FlatMLP:
    return FlatMLP(
        flat_dim=FLAT_DIM,
        hidden=256, depth=3,
        num_domains=12, labels_per_domain=8, dropout=0.1,
    )


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")
    print(f"[rules] {len(DEFAULT_RULES)} 条隐藏规则")

    # ---------- 生成数据 ----------
    print("\n==> 生成合成数据...")
    t0 = time.time()
    train_charts, train_labels, rule_mask = generate_dataset(n=2000, seed=42)
    val_charts, val_labels, _ = generate_dataset(n=500, seed=7)
    train_ds = ChartDataset(train_charts, train_labels)
    val_ds = ChartDataset(val_charts, val_labels)
    print(f"  train={len(train_ds)}, val={len(val_ds)}, elapsed={time.time()-t0:.1f}s")
    print(f"  label positivity rate (train): {train_labels.mean():.3f}")
    print(f"  rule-covered cells: {int(rule_mask.sum())}/{rule_mask.size}")
    # pos_weight = N_neg / N_pos on rule-covered cells
    pos_rate_on_rules = train_labels[:, rule_mask].mean()
    pos_weight = float((1 - pos_rate_on_rules) / max(pos_rate_on_rules, 1e-6))
    print(f"  pos_rate on rule cells: {pos_rate_on_rules:.3f}, pos_weight={pos_weight:.2f}")

    def _cfg(kind: str) -> TrainConfig:
        return TrainConfig(
            epochs=30, batch_size=64, lr=1e-3, device=device,
            model_kind=kind, log_every=5,
            pos_weight=pos_weight, focus_mask=rule_mask,
        )

    # 标记哪些规则是"跨宫"的
    _CROSS = {"对宫", "飞入", "三合"}
    cross_palace_cell: set[tuple[int, int]] = set()
    palace_order = list(PalaceName)
    for r in DEFAULT_RULES:
        d_idx = palace_order.index(r.domain_name)
        if any(k in r.description for k in _CROSS):
            cross_palace_cell.add((d_idx, r.label_idx))

    results: dict[str, dict] = {}
    per_label_by_model: dict[str, list] = {}

    def _train_and_eval(name: str, model, kind: str):
        nonlocal results, per_label_by_model
        torch.manual_seed(0)
        print(f"\n==> 训练 {name}")
        print(f"  params: {count_params(model):,}")
        res = train_model(model, train_ds, val_ds, _cfg(kind))
        _, per_label = evaluate_model(model, val_ds, _cfg(kind))
        results[name] = res["best"]
        per_label_by_model[name] = per_label

    _train_and_eval("GAT", build_gat(), "graph")
    _train_and_eval("FT-Trans", build_ft(), "graph")
    _train_and_eval("FlatMLP", build_mlp(), "flat")

    # ---------- 总体汇总 ----------
    print("\n" + "=" * 70)
    print(f"{'Model':<12} | {'best_auc':<10} | {'best_ap':<10} | {'at epoch':<8}")
    print("-" * 70)
    for name, r in results.items():
        print(f"{name:<12} | {r['macro_auc']:<10.4f} | {r['macro_ap']:<10.4f} | {r['epoch']:<8}")
    print("=" * 70)

    # ---------- 按单宫 / 跨宫 规则分解 ----------
    print("\n按规则类型分解 (AUC):")
    print(f"{'Model':<12} | {'单宫规则':<12} | {'跨宫规则':<12} | {'diff':<8}")
    print("-" * 70)
    for name, per in per_label_by_model.items():
        single_aucs = [m.auc for m in per if (m.domain, m.label) not in cross_palace_cell]
        cross_aucs = [m.auc for m in per if (m.domain, m.label) in cross_palace_cell]
        s_mean = float(np.mean(single_aucs)) if single_aucs else 0.0
        c_mean = float(np.mean(cross_aucs)) if cross_aucs else 0.0
        print(f"{name:<12} | {s_mean:<12.4f} | {c_mean:<12.4f} | {c_mean - s_mean:+.4f}")
    print("=" * 70)

    gat_cross = np.mean([m.auc for m in per_label_by_model["GAT"]
                         if (m.domain, m.label) in cross_palace_cell])
    mlp_cross = np.mean([m.auc for m in per_label_by_model["FlatMLP"]
                         if (m.domain, m.label) in cross_palace_cell])
    print(f"\n核心对比（跨宫规则）：GAT={gat_cross:.4f}  FlatMLP={mlp_cross:.4f}  "
          f"Δ={gat_cross - mlp_cross:+.4f}")
    if gat_cross - mlp_cross > 0.02:
        print("  ✓ GAT 在跨宫规则上明显优于 MLP —— 图结构先验发挥作用")
    else:
        print("  ⚠ 跨宫差距不显著，可能需要更多数据或更复杂的跨宫规则")


if __name__ == "__main__":
    main()
