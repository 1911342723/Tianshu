"""Edge-aware Graph Attention (GAT) —— flat 节点形式（PyG 风格），不依赖 torch_geometric。

为什么用 flat (N_total, D) 而非 (B, N, D)：
  - 每个命盘的飞宫四化方向不同 → 批内 edge_index 不能共享
  - block-diagonal 拼接是 GNN 社区的标准做法，天然支持异构批

核心公式（每个头）：
    alpha_{ij} = softmax_j( LeakyReLU( a_src·W h_i + a_dst·W h_j + a_e·E e_{ij} ) )
    h_i' = Σ_j alpha_{ij} (W h_j + small residual from edge)
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def scatter_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """对 src 按 index 分组做 softmax。

    Args:
        src: (E, H) logits
        index: (E,) 每条边的目标节点索引
        num_nodes: 节点总数

    Returns:
        (E, H) 归一化后的注意力权重
    """
    src_max = torch.full(
        (num_nodes, src.size(1)), float("-inf"),
        device=src.device, dtype=src.dtype,
    )
    idx_exp = index.unsqueeze(-1).expand_as(src)
    src_max.scatter_reduce_(0, idx_exp, src, reduce="amax", include_self=True)
    src_max = torch.where(src_max == float("-inf"), torch.zeros_like(src_max), src_max)
    stable = src - src_max[index]
    exp = stable.exp()
    sum_per = torch.zeros(num_nodes, src.size(1), device=src.device, dtype=src.dtype)
    sum_per.scatter_add_(0, idx_exp, exp)
    return exp / sum_per[index].clamp(min=1e-12)


class EdgeAwareGATLayer(nn.Module):
    """单层 edge-aware GAT（flat 形式）。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_attr_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim 需要能被 num_heads 整除"
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.W_edge = nn.Linear(edge_attr_dim, num_heads * self.head_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_edge = nn.Parameter(torch.empty(num_heads, self.head_dim))

        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        nn.init.xavier_uniform_(self.a_edge)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.W_edge.weight)

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,             # (N, in_dim)
        edge_index: torch.Tensor,    # (2, E)
        edge_attr: torch.Tensor,     # (E, edge_attr_dim)
    ) -> torch.Tensor:
        N = x.size(0)
        E = edge_index.size(1)
        H, D = self.num_heads, self.head_dim

        Wh = self.W(x).view(N, H, D)
        We = self.W_edge(edge_attr).view(E, H, D)

        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        h_src = Wh[src_idx]   # (E, H, D)
        h_dst = Wh[dst_idx]

        logits_src = (h_src * self.a_src).sum(dim=-1)    # (E, H)
        logits_dst = (h_dst * self.a_dst).sum(dim=-1)
        logits_edge = (We * self.a_edge).sum(dim=-1)
        logits = self.leaky_relu(logits_src + logits_dst + logits_edge)

        alpha = scatter_softmax(logits, dst_idx, N)      # (E, H)
        alpha = self.dropout(alpha)

        # 消息 = alpha * (W h_src + 0.1 * W_e e)  —— 让边类型直接注入
        msg = alpha.unsqueeze(-1) * (h_src + We * 0.1)   # (E, H, D)

        out = torch.zeros(N, H, D, device=x.device, dtype=x.dtype)
        out.index_add_(0, dst_idx, msg)
        return out.reshape(N, H * D)


class EdgeAwareGAT(nn.Module):
    """多层 GAT，带 residual + LayerNorm。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        edge_attr_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_proj = nn.ModuleList()

        prev_dim = in_dim
        for _ in range(num_layers):
            self.layers.append(
                EdgeAwareGATLayer(
                    in_dim=prev_dim,
                    out_dim=hidden_dim,
                    edge_attr_dim=edge_attr_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.res_proj.append(
                nn.Linear(prev_dim, hidden_dim) if prev_dim != hidden_dim else nn.Identity()
            )
            prev_dim = hidden_dim

        self.out_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,               # (N, in_dim)
        edge_index: torch.Tensor,      # (2, E)
        edge_attr: torch.Tensor,       # (E, edge_attr_dim)
    ) -> torch.Tensor:
        for layer, norm, res in zip(self.layers, self.norms, self.res_proj):
            h = layer(x, edge_index, edge_attr)
            x = norm(h + res(x))
            x = F.gelu(x)
        return x
