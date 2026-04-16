"""Phase 2 实验：GAT Attention 可视化分析。

目标：
  1. 用合成数据训练 GAT 到收敛
  2. 提取 attention 权重，映射回 12 宫
  3. 分析 attention 与先验结构（对宫/三合/飞化）的对齐度
  4. 生成论文级可视化图表

输出：
  - experiments/outputs/attention_heatmap_layer{i}.png
  - experiments/outputs/structure_alignment.png
  - experiments/outputs/attention_analysis.txt  (数值报告)

对应论文 RQ4：GAT 是否学到了紫微斗数的宫位关系？
"""
from __future__ import annotations

import sys
from pathlib import Path

# 确保 src 在路径中
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from tianshu.data.synthetic import generate_dataset, DEFAULT_RULES
from tianshu.models import (
    TianShuConfig,
    TianShuModel,
    collate_charts,
)
from tianshu.models.attention_viz import (
    AttentionExtractor,
    attention_to_palace_matrix,
    analyze_structure_alignment,
    extract_and_analyze,
    plot_attention_heatmap,
    plot_structure_comparison,
    StructureAlignment,
)
from tianshu.priors.graph_encoder import encode_graph
from tianshu.training.dataset import ChartDataset, make_dataloader
from tianshu.training.loop import TrainConfig, train_model


def main():
    print("=" * 60)
    print("Phase 2: GAT Attention Analysis")
    print("=" * 60)

    # ----------------------------------------------------------
    # 1. 生成合成数据
    # ----------------------------------------------------------
    print("\n[1/5] Generating synthetic data...")
    N_TRAIN, N_VAL = 2000, 500
    charts_all, labels_all, rule_mask = generate_dataset(
        n=N_TRAIN + N_VAL,
        rules=DEFAULT_RULES,
        seed=42,
        birth_year=2000,
    )
    train_charts = charts_all[:N_TRAIN]
    train_labels = labels_all[:N_TRAIN]
    val_charts = charts_all[N_TRAIN:]
    val_labels = labels_all[N_TRAIN:]

    train_ds = ChartDataset(train_charts, train_labels)
    val_ds = ChartDataset(val_charts, val_labels)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")
    print(f"  Rule-covered cells: {rule_mask.sum()} / {rule_mask.size}")

    # ----------------------------------------------------------
    # 2. 训练 GAT 模型
    # ----------------------------------------------------------
    print("\n[2/5] Training GAT model...")
    cfg = TianShuConfig(
        star_dim=32,
        palace_hidden=64,
        gnn_hidden=128,
        gnn_layers=3,
        gnn_heads=4,
        labels_per_domain=8,
        dropout=0.1,
    )
    model = TianShuModel(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {n_params:,}")

    train_cfg = TrainConfig(
        epochs=40,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        device="cpu",
        log_every=10,
        model_kind="graph",
        pos_weight=3.0,
        focus_mask=rule_mask,
    )
    result = train_model(model, train_ds, val_ds, train_cfg)
    best = result["best"]
    print(f"\n  Best epoch: {best['epoch']}")
    print(f"  Best val AUC: {best['macro_auc']:.4f}")
    print(f"  Best val AP:  {best['macro_ap']:.4f}")

    # ----------------------------------------------------------
    # 3. 提取 Attention
    # ----------------------------------------------------------
    print("\n[3/5] Extracting attention weights...")
    model.eval()

    # 取几个有代表性的样本
    sample_indices = [0, 1, 2, 3, 4]
    sample_charts = [val_charts[i] for i in sample_indices]
    sample_graphs = [encode_graph(c) for c in sample_charts]
    batch = collate_charts(sample_charts, sample_graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)
    capture = extractor.get_captures()[0]

    num_layers = len(capture.layer_attentions)
    num_heads = capture.layer_attentions[0].size(1)
    print(f"  Layers: {num_layers}, Heads per layer: {num_heads}")

    # ----------------------------------------------------------
    # 4. 分析结构对齐度
    # ----------------------------------------------------------
    print("\n[4/5] Analyzing structure alignment...")

    # 对每个样本、每层做分析
    all_alignments: list[tuple[str, StructureAlignment]] = []
    per_sample_alignments: list[list[StructureAlignment]] = []

    for s_idx in range(len(sample_indices)):
        sample_aligns = []
        for layer_idx in range(num_layers):
            alignment = analyze_structure_alignment(
                capture, layer_idx=layer_idx, sample_idx=s_idx
            )
            sample_aligns.append(alignment)
        per_sample_alignments.append(sample_aligns)

    # 按层聚合（所有样本平均）
    for layer_idx in range(num_layers):
        opp = np.mean([a[layer_idx].opposite_attention for a in per_sample_alignments])
        tri = np.mean([a[layer_idx].trine_attention for a in per_sample_alignments])
        adj = np.mean([a[layer_idx].adjacent_attention for a in per_sample_alignments])
        fly = np.mean([a[layer_idx].fly_sihua_attention for a in per_sample_alignments])
        slf = np.mean([a[layer_idx].self_loop_attention for a in per_sample_alignments])
        ratio_opp = opp / adj if adj > 1e-8 else float("inf")
        ratio_tri = tri / adj if adj > 1e-8 else float("inf")

        agg = StructureAlignment(
            opposite_attention=float(opp),
            trine_attention=float(tri),
            adjacent_attention=float(adj),
            fly_sihua_attention=float(fly),
            self_loop_attention=float(slf),
            opposite_vs_adjacent_ratio=float(ratio_opp),
            trine_vs_adjacent_ratio=float(ratio_tri),
        )
        all_alignments.append((f"Layer {layer_idx + 1}", agg))

    # 打印报告
    print("\n  Layer | Opposite | Trine  | Adjacent | Fly    | Self   | Opp/Adj | Tri/Adj")
    print("  " + "-" * 80)
    for name, a in all_alignments:
        print(
            f"  {name:7s} | {a.opposite_attention:.4f}   | {a.trine_attention:.4f} | "
            f"{a.adjacent_attention:.4f}   | {a.fly_sihua_attention:.4f} | {a.self_loop_attention:.4f} | "
            f"{a.opposite_vs_adjacent_ratio:.2f}x   | {a.trine_vs_adjacent_ratio:.2f}x"
        )

    # ----------------------------------------------------------
    # 5. 生成可视化
    # ----------------------------------------------------------
    print("\n[5/5] Generating visualizations...")
    output_dir = ROOT / "experiments" / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 5a. 每层的 attention heatmap（用第一个样本）
    for layer_idx in range(num_layers):
        matrix = attention_to_palace_matrix(capture, layer_idx=layer_idx, sample_idx=0)
        plot_attention_heatmap(
            matrix,
            chart=sample_charts[0],
            title=f"GAT Attention - Layer {layer_idx + 1} (Sample 0)",
            save_path=str(output_dir / f"attention_heatmap_layer{layer_idx + 1}.png"),
        )
        print(f"  Saved: attention_heatmap_layer{layer_idx + 1}.png")

    # 5b. 每个 head 的 attention heatmap（最后一层）
    for head_idx in range(num_heads):
        matrix = attention_to_palace_matrix(
            capture, layer_idx=-1, head_idx=head_idx, sample_idx=0
        )
        plot_attention_heatmap(
            matrix,
            chart=sample_charts[0],
            title=f"GAT Attention - Layer {num_layers}, Head {head_idx + 1}",
            save_path=str(output_dir / f"attention_heatmap_L{num_layers}_H{head_idx + 1}.png"),
        )
        print(f"  Saved: attention_heatmap_L{num_layers}_H{head_idx + 1}.png")

    # 5c. 结构对齐度对比图
    plot_structure_comparison(
        all_alignments,
        title="Attention vs Prior Structure (averaged over 5 samples)",
        save_path=str(output_dir / "structure_alignment.png"),
    )
    print("  Saved: structure_alignment.png")

    # 5d. 文本报告
    report_path = output_dir / "attention_analysis.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("GAT Attention Structure Alignment Analysis\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Training: {N_TRAIN} samples, {train_cfg.epochs} epochs\n")
        f.write(f"Best val AUC: {best['macro_auc']:.4f} (epoch {best['epoch']})\n")
        f.write(f"Best val AP:  {best['macro_ap']:.4f}\n\n")
        f.write(f"Model: {num_layers} GAT layers, {num_heads} heads, {n_params:,} params\n\n")
        f.write("Structure Alignment (averaged over 5 validation samples):\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Layer':<10} {'Opposite':>10} {'Trine':>10} {'Adjacent':>10} "
                f"{'Fly':>10} {'Self':>10} {'Opp/Adj':>10} {'Tri/Adj':>10}\n")
        for name, a in all_alignments:
            f.write(
                f"{name:<10} {a.opposite_attention:>10.4f} {a.trine_attention:>10.4f} "
                f"{a.adjacent_attention:>10.4f} {a.fly_sihua_attention:>10.4f} "
                f"{a.self_loop_attention:>10.4f} {a.opposite_vs_adjacent_ratio:>9.2f}x "
                f"{a.trine_vs_adjacent_ratio:>9.2f}x\n"
            )
        f.write("\n")
        f.write("Interpretation:\n")
        f.write("  - Opp/Adj > 1.0: Model attends more to opposite palaces than adjacent\n")
        f.write("  - Tri/Adj > 1.0: Model attends more to trine palaces than adjacent\n")
        f.write("  - Higher ratios = stronger alignment with Zi Wei Dou Shu theory\n")
    print(f"  Saved: attention_analysis.txt")

    print("\n" + "=" * 60)
    print("Done! Check experiments/outputs/ for results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
