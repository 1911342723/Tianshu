"""图编码器：把命盘转成 GNN 能吃的图结构。

核心思想：12 宫是 12 个节点，节点特征 = 宫内星曜嵌入；
边是宫与宫之间的先验关系（对宫、三合、邻宫、飞宫四化）。

这是 GAT 的直接输入，是 Phase 1 神经网络的"骨架"。

输出数据结构（与 torch_geometric 兼容）：
    node_features: (12, F)       每宫的特征向量
    edge_index:    (2, E)        边的起止节点索引
    edge_attr:     (E, A)        边类型 / 四化类型的 one-hot
    palace_names:  (12,)         每个节点对应的宫名（便于下游多任务头）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from tianshu.ziwei.constants import (
    AUXILIARY_STARS,
    EARTHLY_BRANCHES,
    MAIN_STARS,
    SIHUA_BY_STEM,
)
from tianshu.ziwei.schema import Chart, Palace, PalaceName, SihuaType

# ==================================================================
# 节点特征维度
# ==================================================================
_MAIN_STAR_IDX: Final[dict[str, int]] = {s: i for i, s in enumerate(MAIN_STARS)}     # 14
_AUX_STAR_IDX: Final[dict[str, int]] = {s: i for i, s in enumerate(AUXILIARY_STARS)} # 14
_SIHUA_IDX: Final[dict[SihuaType, int]] = {t: i for i, t in enumerate(SihuaType)}    # 4

# 每个节点特征构成：
#   [main_stars_presence   (14)]  主星在位 one-hot
#   [main_stars_brightness (14)]  主星庙旺打分 (0-1)
#   [main_stars_sihua      (14*4)] 每颗主星的四化强度
#   [aux_stars_presence    (14)]  辅星在位 one-hot
#   [flags                 (4)]   [is_ming, is_body, is_laiyin, is_empty]
#   [palace_one_hot        (12)]  宫名 one-hot（给多任务头用）
#   [stem_one_hot          (10)]  宫位天干 one-hot
_FEAT_LAYOUT: Final[tuple[tuple[str, int], ...]] = (
    ("main_presence", 14),
    ("main_brightness", 14),
    ("main_sihua", 14 * 4),
    ("aux_presence", 14),
    ("flags", 4),
    ("palace_onehot", 12),
    ("stem_onehot", 10),
)
NODE_FEATURE_DIM: Final[int] = sum(d for _, d in _FEAT_LAYOUT)  # = 126


_STEMS: Final[tuple[str, ...]] = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")
_STEM_IDX: Final[dict[str, int]] = {s: i for i, s in enumerate(_STEMS)}


# ==================================================================
# 边类型
# ==================================================================
class EdgeKind:
    """边类型常量。"""
    OPPOSITE = 0       # 对宫（六冲）
    TRINE = 1          # 三合
    ADJACENT_FWD = 2   # 相邻（顺时针）
    ADJACENT_BWD = 3   # 相邻（逆时针）
    FLY_LU = 4         # 飞宫化禄（有向）
    FLY_QUAN = 5       # 飞宫化权
    FLY_KE = 6         # 飞宫化科
    FLY_JI = 7         # 飞宫化忌
    SELF_LOOP = 8      # 自环（融入节点自身信息）

    NUM_KINDS = 9


EDGE_ATTR_DIM: Final[int] = EdgeKind.NUM_KINDS


# ==================================================================
# 数据容器
# ==================================================================
@dataclass
class ChartGraph:
    node_features: np.ndarray   # (12, NODE_FEATURE_DIM)
    edge_index: np.ndarray      # (2, E)  int64
    edge_attr: np.ndarray       # (E, EDGE_ATTR_DIM) float32
    palace_names: list[PalaceName]   # 12 个，和节点顺序一一对应
    branch_of_node: list[str]   # 12 个，每节点的地支
    subject_id: str = ""

    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]


# ==================================================================
# 节点特征编码
# ==================================================================
def _encode_palace_node(
    palace: Palace,
    node_idx: int,
) -> np.ndarray:
    feat = np.zeros(NODE_FEATURE_DIM, dtype=np.float32)
    offset = 0

    # main_presence (14)
    for s in palace.main_stars:
        if s.name in _MAIN_STAR_IDX:
            feat[offset + _MAIN_STAR_IDX[s.name]] = 1.0
    offset += 14

    # main_brightness (14)
    for s in palace.main_stars:
        if s.name in _MAIN_STAR_IDX:
            feat[offset + _MAIN_STAR_IDX[s.name]] = s.brightness_score()
    offset += 14

    # main_sihua (14*4) - 每主星的 (禄,权,科,忌) 强度
    for s in palace.main_stars:
        if s.name in _MAIN_STAR_IDX:
            star_off = offset + _MAIN_STAR_IDX[s.name] * 4
            for sh in s.sihua:
                feat[star_off + _SIHUA_IDX[sh.type]] = 1.0
    offset += 14 * 4

    # aux_presence (14)
    for s in palace.aux_stars:
        if s.name in _AUX_STAR_IDX:
            feat[offset + _AUX_STAR_IDX[s.name]] = 1.0
    offset += 14

    # flags (4)
    feat[offset + 0] = 1.0 if palace.name == PalaceName.MING else 0.0
    feat[offset + 1] = 1.0 if palace.is_body_palace else 0.0
    feat[offset + 2] = 1.0 if palace.is_laiyin_palace else 0.0
    feat[offset + 3] = 1.0 if not palace.main_stars else 0.0  # 空宫
    offset += 4

    # palace_onehot (12)
    palace_order = list(PalaceName)
    feat[offset + palace_order.index(palace.name)] = 1.0
    offset += 12

    # stem_onehot (10)
    if palace.stem in _STEM_IDX:
        feat[offset + _STEM_IDX[palace.stem]] = 1.0
    offset += 10

    assert offset == NODE_FEATURE_DIM, f"节点特征偏移不符: {offset} vs {NODE_FEATURE_DIM}"
    return feat


# ==================================================================
# 边构造
# ==================================================================
_TRINE_GROUPS: Final[tuple[tuple[int, int, int], ...]] = (
    (2, 6, 10),   # 寅午戌 - 火局
    (3, 7, 11),   # 卯未亥 - 木局
    (4, 8, 0),    # 辰申子 - 水局
    (5, 9, 1),    # 巳酉丑 - 金局
)


def _one_hot_edge(kind: int) -> np.ndarray:
    v = np.zeros(EDGE_ATTR_DIM, dtype=np.float32)
    v[kind] = 1.0
    return v


def _build_edges(
    chart: Chart,
    branch_to_node: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """构造 edge_index 和 edge_attr。

    约定：无向边添加两条有向边（u->v, v->u）。飞宫四化是天然有向的。
    """
    edges_src: list[int] = []
    edges_dst: list[int] = []
    edges_attr: list[np.ndarray] = []

    def add_undirected(a: int, b: int, kind: int) -> None:
        if a == b:
            return
        edges_src.append(a); edges_dst.append(b); edges_attr.append(_one_hot_edge(kind))
        edges_src.append(b); edges_dst.append(a); edges_attr.append(_one_hot_edge(kind))

    def add_directed(a: int, b: int, kind: int) -> None:
        edges_src.append(a); edges_dst.append(b); edges_attr.append(_one_hot_edge(kind))

    # 1) 对宫（6 对无向）
    for i in range(6):
        a = branch_to_node[EARTHLY_BRANCHES[i]]
        b = branch_to_node[EARTHLY_BRANCHES[(i + 6) % 12]]
        add_undirected(a, b, EdgeKind.OPPOSITE)

    # 2) 三合（4 组，每组 3 条无向边）
    for group in _TRINE_GROUPS:
        a = branch_to_node[EARTHLY_BRANCHES[group[0]]]
        b = branch_to_node[EARTHLY_BRANCHES[group[1]]]
        c = branch_to_node[EARTHLY_BRANCHES[group[2]]]
        add_undirected(a, b, EdgeKind.TRINE)
        add_undirected(b, c, EdgeKind.TRINE)
        add_undirected(a, c, EdgeKind.TRINE)

    # 3) 相邻（12 条顺时针 + 12 条逆时针）
    for i in range(12):
        a = branch_to_node[EARTHLY_BRANCHES[i]]
        b = branch_to_node[EARTHLY_BRANCHES[(i + 1) % 12]]
        add_directed(a, b, EdgeKind.ADJACENT_FWD)
        add_directed(b, a, EdgeKind.ADJACENT_BWD)

    # 4) 飞宫四化（有向）：每宫的天干触发 4 条有向边，指向化出星所在宫
    star_location: dict[str, int] = {}  # 主星名 -> 节点索引
    for p in chart.palaces.values():
        for s in p.main_stars:
            star_location[s.name] = branch_to_node[p.branch]

    edge_kind_by_sihua = {
        0: EdgeKind.FLY_LU, 1: EdgeKind.FLY_QUAN,
        2: EdgeKind.FLY_KE, 3: EdgeKind.FLY_JI,
    }
    for p in chart.palaces.values():
        if p.stem not in SIHUA_BY_STEM:
            continue
        src = branch_to_node[p.branch]
        stars = SIHUA_BY_STEM[p.stem]
        for sihua_idx, star_name in enumerate(stars):
            if star_name in star_location:
                dst = star_location[star_name]
                add_directed(src, dst, edge_kind_by_sihua[sihua_idx])

    # 5) 自环（让每个节点包含自身信息）
    for i in range(12):
        add_directed(i, i, EdgeKind.SELF_LOOP)

    edge_index = np.stack([np.array(edges_src, dtype=np.int64),
                           np.array(edges_dst, dtype=np.int64)], axis=0)
    edge_attr = np.stack(edges_attr, axis=0) if edges_attr else np.zeros((0, EDGE_ATTR_DIM), dtype=np.float32)
    return edge_index, edge_attr


# ==================================================================
# 主入口
# ==================================================================
def encode_graph(chart: Chart) -> ChartGraph:
    """把 Chart 编码成 ChartGraph。

    节点顺序：按地支 子 丑 寅 ... 亥 （idx 0-11）。
    """
    # 1. 节点特征
    palace_order = list(PalaceName)
    node_features = np.zeros((12, NODE_FEATURE_DIM), dtype=np.float32)
    palace_names: list[PalaceName] = [PalaceName.MING] * 12
    branch_of_node: list[str] = list(EARTHLY_BRANCHES)
    branch_to_node: dict[str, int] = {b: i for i, b in enumerate(EARTHLY_BRANCHES)}

    for p in chart.palaces.values():
        idx = branch_to_node[p.branch]
        node_features[idx] = _encode_palace_node(p, idx)
        palace_names[idx] = p.name

    # 2. 边
    edge_index, edge_attr = _build_edges(chart, branch_to_node)

    return ChartGraph(
        node_features=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        palace_names=palace_names,
        branch_of_node=branch_of_node,
        subject_id=chart.subject_id,
    )


__all__ = [
    "ChartGraph",
    "EdgeKind",
    "NODE_FEATURE_DIM",
    "EDGE_ATTR_DIM",
    "encode_graph",
]
