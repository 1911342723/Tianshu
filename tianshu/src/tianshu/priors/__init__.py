"""符号先验 → 向量编码层。

提供三种编码方式：
  - flat_encoder: 扁平向量（兼容任何 MLP/LR baseline）
  - graph_encoder: 12节点的图（用于 GNN）— Phase 1 添加
  - prototype_embed: 14主星的 prototype 嵌入空间 — Phase 1 添加
"""
from tianshu.priors.flat_encoder import encode_flat, FLAT_FEATURE_NAMES
from tianshu.priors.graph_encoder import (
    ChartGraph,
    EdgeKind,
    NODE_FEATURE_DIM,
    EDGE_ATTR_DIM,
    encode_graph,
)

__all__ = [
    "encode_flat",
    "FLAT_FEATURE_NAMES",
    "ChartGraph",
    "EdgeKind",
    "NODE_FEATURE_DIM",
    "EDGE_ATTR_DIM",
    "encode_graph",
]
