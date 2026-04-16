"""神经网络模块。

架构选型说明（Phase 1）：

  ┌─────────────────────────────────────────────────────────┐
  │ 1. StarEmbedding       14 主星 prototype 嵌入            │
  │    + 四化方向向量（禄/权/科/忌）                          │
  │                                                          │
  │ 2. PalaceEncoder       把宫内星曜+辅星+标志融合成宫向量   │
  │                                                          │
  │ 3. PalaceGAT           12 宫图注意力，消息传递            │
  │    - 多种边类型（对宫/三合/邻宫/飞化）                    │
  │    - 使用 edge_attr 作为注意力系数的 gate                 │
  │                                                          │
  │ 4. MultiTaskHeads      12 宫对应 12 个 domain 的任务头   │
  │    - 每个头输出一个事件概率（multi-label）                │
  │                                                          │
  │ 5. HybridHead（可选）   把符号断言命中作为"硬特征"接入    │
  └─────────────────────────────────────────────────────────┘

为什么不是 Transformer？
  - 命盘是固定 12 节点的图，不是序列；图先验（对宫三合）让 GAT 更高效
  - 样本量预期较小（Phase 1: N≈500），Transformer 容易过拟合
  - Phase 2 才引入 Mamba 处理大限流年时序（120 步）
"""
from tianshu.models.star_embedding import StarEmbedding
from tianshu.models.palace_encoder import PalaceEncoder
from tianshu.models.gat import EdgeAwareGAT, EdgeAwareGATLayer
from tianshu.models.tianshu_model import TianShuModel, TianShuConfig, TianShuBatch
from tianshu.models.collate import collate_charts, chart_to_tensors
from tianshu.models.ft_transformer import FTTransformer, FTTransformerConfig, FlatMLP
from tianshu.models.mamba_temporal import (
    MambaTemporalHead,
    MambaTemporalConfig,
    SelectiveSSM,
    MambaBlock,
    build_temporal_features_from_chart,
    TEMPORAL_STEP_DIM,
)
from tianshu.models.attention_viz import (
    AttentionExtractor,
    AttentionCapture,
    attention_to_palace_matrix,
    analyze_structure_alignment,
    extract_and_analyze,
)

__all__ = [
    "StarEmbedding",
    "PalaceEncoder",
    "EdgeAwareGAT",
    "EdgeAwareGATLayer",
    "TianShuModel",
    "TianShuConfig",
    "TianShuBatch",
    "collate_charts",
    "chart_to_tensors",
    "FTTransformer",
    "FTTransformerConfig",
    "FlatMLP",
    "MambaTemporalHead",
    "MambaTemporalConfig",
    "SelectiveSSM",
    "MambaBlock",
    "build_temporal_features_from_chart",
    "TEMPORAL_STEP_DIM",
    "AttentionExtractor",
    "AttentionCapture",
    "attention_to_palace_matrix",
    "analyze_structure_alignment",
    "extract_and_analyze",
]
