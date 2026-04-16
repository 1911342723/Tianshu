"""GAT Attention 可视化：把注意力权重投回 12 宫，验证模型是否"看"对宫/三合。

核心功能：
  1. 从 GAT 提取每层每头的 attention weights
  2. 把 attention 映射回 12 宫 × 12 宫的矩阵
  3. 与先验结构（对宫、三合、飞宫四化）做对比分析
  4. 生成可视化图表

用途：
  - 验证 GAT 是否学到了紫微斗数的宫位关系
  - 发现模型可能学到的新关系（超越传统理论）
  - 论文中的可解释性分析
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch import nn

from tianshu.models.gat import EdgeAwareGATLayer, scatter_softmax
from tianshu.ziwei.constants import EARTHLY_BRANCHES
from tianshu.ziwei.schema import Chart, PalaceName


# ==================================================================
# Attention 提取 Hook
# ==================================================================
@dataclass
class AttentionCapture:
    """存储从 GAT 层捕获的 attention 权重。"""
    # 每层的 attention: list of (E, H) tensors
    layer_attentions: list[torch.Tensor] = field(default_factory=list)
    # 对应的 edge_index: (2, E)
    edge_index: Optional[torch.Tensor] = None
    # 节点数
    num_nodes: int = 0


class AttentionExtractor:
    """通过 forward hook 从 GAT 层提取 attention 权重。

    用法：
        extractor = AttentionExtractor(model.gnn)
        with extractor:
            out = model(batch)
        captures = extractor.get_captures()
    """

    def __init__(self, gat: nn.Module) -> None:
        self.gat = gat
        self._captures: list[AttentionCapture] = []
        self._hooks: list[torch.utils.hooks.RemovableHook] = []

    def __enter__(self) -> "AttentionExtractor":
        self._captures = []
        capture = AttentionCapture()
        self._captures.append(capture)

        for layer in self.gat.layers:
            hook = layer.register_forward_hook(self._make_hook(capture))
            self._hooks.append(hook)
        return self

    def __exit__(self, *args: object) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _make_hook(self, capture: AttentionCapture):
        def hook_fn(module: EdgeAwareGATLayer, inputs: tuple, output: torch.Tensor) -> None:
            x, edge_index, edge_attr = inputs
            N = x.size(0)
            E = edge_index.size(1)
            H = module.num_heads
            D = module.head_dim

            Wh = module.W(x).view(N, H, D)
            We = module.W_edge(edge_attr).view(E, H, D)

            src_idx = edge_index[0]
            dst_idx = edge_index[1]

            h_src = Wh[src_idx]
            h_dst = Wh[dst_idx]

            logits_src = (h_src * module.a_src).sum(dim=-1)
            logits_dst = (h_dst * module.a_dst).sum(dim=-1)
            logits_edge = (We * module.a_edge).sum(dim=-1)
            logits = module.leaky_relu(logits_src + logits_dst + logits_edge)

            alpha = scatter_softmax(logits, dst_idx, N)  # (E, H)

            capture.layer_attentions.append(alpha.detach().cpu())
            capture.edge_index = edge_index.detach().cpu()
            capture.num_nodes = N

        return hook_fn

    def get_captures(self) -> list[AttentionCapture]:
        return self._captures


# ==================================================================
# Attention → 12×12 宫位矩阵
# ==================================================================
def attention_to_palace_matrix(
    capture: AttentionCapture,
    layer_idx: int = -1,
    head_idx: Optional[int] = None,
    sample_idx: int = 0,
    num_palaces: int = 12,
) -> np.ndarray:
    """把 GAT attention 权重转换为 12×12 的宫位注意力矩阵。

    Args:
        capture: AttentionCapture 对象
        layer_idx: 使用哪一层的 attention（-1 = 最后一层）
        head_idx: 使用哪个 head（None = 所有 head 平均）
        sample_idx: batch 中的第几个样本
        num_palaces: 宫位数（默认 12）

    Returns:
        (12, 12) 矩阵，matrix[i][j] = 宫 j 对宫 i 的注意力权重
    """
    alpha = capture.layer_attentions[layer_idx]  # (E, H)
    edge_index = capture.edge_index  # (2, E)

    if head_idx is not None:
        alpha = alpha[:, head_idx:head_idx + 1]  # (E, 1)
    alpha_mean = alpha.mean(dim=-1).numpy()  # (E,)

    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()

    # 提取该样本的边（block-diagonal 中的偏移）
    offset = sample_idx * num_palaces
    mask = (src >= offset) & (src < offset + num_palaces)
    local_src = src[mask] - offset
    local_dst = dst[mask] - offset
    local_alpha = alpha_mean[mask]

    matrix = np.zeros((num_palaces, num_palaces), dtype=np.float32)
    for s, d, a in zip(local_src, local_dst, local_alpha):
        matrix[d, s] += a  # matrix[dst][src] = attention from src to dst

    return matrix


# ==================================================================
# 先验结构对比分析
# ==================================================================
@dataclass
class StructureAlignment:
    """注意力与先验结构的对齐度分析结果。"""
    opposite_attention: float    # 对宫边的平均注意力
    trine_attention: float       # 三合边的平均注意力
    adjacent_attention: float    # 邻宫边的平均注意力
    fly_sihua_attention: float   # 飞宫四化边的平均注意力
    self_loop_attention: float   # 自环的平均注意力
    # 对比：如果对宫/三合注意力 > 邻宫注意力，说明模型学到了结构
    opposite_vs_adjacent_ratio: float
    trine_vs_adjacent_ratio: float


def analyze_structure_alignment(
    capture: AttentionCapture,
    layer_idx: int = -1,
    sample_idx: int = 0,
    num_palaces: int = 12,
) -> StructureAlignment:
    """分析 attention 权重与先验结构的对齐程度。"""
    from tianshu.priors.graph_encoder import EdgeKind

    alpha = capture.layer_attentions[layer_idx]
    alpha_mean = alpha.mean(dim=-1).numpy()
    edge_index = capture.edge_index

    # 提取边类型（从 edge_attr 推断，或从 edge_index 的结构推断）
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()

    offset = sample_idx * num_palaces
    mask = (src >= offset) & (src < offset + num_palaces)
    local_src = src[mask] - offset
    local_dst = dst[mask] - offset
    local_alpha = alpha_mean[mask]

    # 分类边
    opposite_alphas = []
    trine_alphas = []
    adjacent_alphas = []
    fly_alphas = []
    self_alphas = []

    _TRINE_SETS = [
        {2, 6, 10}, {3, 7, 11}, {4, 8, 0}, {5, 9, 1},
    ]

    for s, d, a in zip(local_src, local_dst, local_alpha):
        if s == d:
            self_alphas.append(a)
        elif (s + 6) % 12 == d or (d + 6) % 12 == s:
            opposite_alphas.append(a)
        elif any(s in g and d in g for g in _TRINE_SETS):
            trine_alphas.append(a)
        elif abs(s - d) == 1 or abs(s - d) == 11:
            adjacent_alphas.append(a)
        else:
            fly_alphas.append(a)

    def safe_mean(lst: list) -> float:
        return float(np.mean(lst)) if lst else 0.0

    opp = safe_mean(opposite_alphas)
    tri = safe_mean(trine_alphas)
    adj = safe_mean(adjacent_alphas)
    fly = safe_mean(fly_alphas)
    slf = safe_mean(self_alphas)

    return StructureAlignment(
        opposite_attention=opp,
        trine_attention=tri,
        adjacent_attention=adj,
        fly_sihua_attention=fly,
        self_loop_attention=slf,
        opposite_vs_adjacent_ratio=opp / adj if adj > 1e-8 else float("inf"),
        trine_vs_adjacent_ratio=tri / adj if adj > 1e-8 else float("inf"),
    )


# ==================================================================
# 可视化（matplotlib）
# ==================================================================
def plot_attention_heatmap(
    matrix: np.ndarray,
    chart: Optional[Chart] = None,
    title: str = "GAT Attention Heatmap",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (10, 8),
) -> None:
    """绘制 12×12 宫位注意力热力图。

    行 = 目标宫（接收注意力），列 = 源宫（发送注意力）。
    """
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    # 宫位标签
    if chart is not None:
        labels = []
        for i in range(12):
            branch = EARTHLY_BRANCHES[i]
            palace = chart.palace_by_branch(branch)
            if palace:
                pname = palace.name.value[:2]  # 取前两个字
                stars = "/".join(s.name for s in palace.main_stars[:2]) or "-"
                labels.append(f"{pname}\n{branch}\n{stars}")
            else:
                labels.append(branch)
    else:
        labels = list(EARTHLY_BRANCHES)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(12))
    ax.set_yticks(range(12))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Source Palace (attention from)")
    ax.set_ylabel("Target Palace (attention to)")
    ax.set_title(title)

    # 标注对宫关系
    for i in range(6):
        j = (i + 6) % 12
        ax.plot(i, j, "s", color="blue", markersize=8, fillstyle="none", linewidth=2)
        ax.plot(j, i, "s", color="blue", markersize=8, fillstyle="none", linewidth=2)

    # 标注三合关系
    trine_groups = [(2, 6, 10), (3, 7, 11), (4, 8, 0), (5, 9, 1)]
    for group in trine_groups:
        for a in group:
            for b in group:
                if a != b:
                    ax.plot(a, b, "^", color="green", markersize=6, fillstyle="none")

    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_structure_comparison(
    alignments: list[tuple[str, StructureAlignment]],
    title: str = "Attention vs Prior Structure",
    save_path: Optional[str] = None,
) -> None:
    """对比不同层/头的注意力与先验结构对齐度。"""
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    labels = [name for name, _ in alignments]
    opposite = [a.opposite_attention for _, a in alignments]
    trine = [a.trine_attention for _, a in alignments]
    adjacent = [a.adjacent_attention for _, a in alignments]
    fly = [a.fly_sihua_attention for _, a in alignments]
    self_loop = [a.self_loop_attention for _, a in alignments]

    x = np.arange(len(labels))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - 2 * width, opposite, width, label="Opposite (对宫)", color="#e74c3c")
    ax.bar(x - width, trine, width, label="Trine (三合)", color="#2ecc71")
    ax.bar(x, adjacent, width, label="Adjacent (邻宫)", color="#3498db")
    ax.bar(x + width, fly, width, label="Fly Sihua (飞化)", color="#f39c12")
    ax.bar(x + 2 * width, self_loop, width, label="Self Loop", color="#95a5a6")

    ax.set_xlabel("Layer / Head")
    ax.set_ylabel("Mean Attention Weight")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# ==================================================================
# 便捷接口
# ==================================================================
def extract_and_analyze(
    model: nn.Module,
    batch: "TianShuBatch",  # type: ignore
    chart: Optional[Chart] = None,
    sample_idx: int = 0,
) -> dict:
    """一键提取 attention 并分析。

    Returns:
        dict with:
            "matrices": list of (12, 12) attention matrices per layer
            "alignments": list of StructureAlignment per layer
            "capture": AttentionCapture object
    """
    extractor = AttentionExtractor(model.gnn)
    with extractor:
        model.eval()
        with torch.no_grad():
            model(batch)

    captures = extractor.get_captures()
    if not captures:
        return {"matrices": [], "alignments": [], "capture": None}

    capture = captures[0]
    matrices = []
    alignments = []

    for layer_idx in range(len(capture.layer_attentions)):
        mat = attention_to_palace_matrix(capture, layer_idx=layer_idx, sample_idx=sample_idx)
        matrices.append(mat)
        alignment = analyze_structure_alignment(capture, layer_idx=layer_idx, sample_idx=sample_idx)
        alignments.append(alignment)

    return {
        "matrices": matrices,
        "alignments": alignments,
        "capture": capture,
    }
