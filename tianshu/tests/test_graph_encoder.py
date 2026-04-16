"""graph_encoder.py 单测。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tianshu.priors.graph_encoder import (
    EDGE_ATTR_DIM,
    EdgeKind,
    NODE_FEATURE_DIM,
    encode_graph,
)
from tianshu.ziwei import parse_wenmo_md

DATA = Path(__file__).parents[1] / "data" / "raw"


def test_graph_shape():
    chart = parse_wenmo_md(DATA / "fang.md")
    g = encode_graph(chart)
    assert g.node_features.shape == (12, NODE_FEATURE_DIM)
    assert g.edge_index.shape[0] == 2
    assert g.edge_attr.shape[0] == g.edge_index.shape[1]
    assert g.edge_attr.shape[1] == EDGE_ATTR_DIM


def test_graph_edges_contain_expected():
    chart = parse_wenmo_md(DATA / "fang.md")
    g = encode_graph(chart)
    kinds = g.edge_attr.argmax(axis=1)
    # 对宫 6 对 = 12 条有向
    assert (kinds == EdgeKind.OPPOSITE).sum() == 12
    # 三合 4 组 × 3 条无向 = 24 条有向
    assert (kinds == EdgeKind.TRINE).sum() == 24
    # 相邻顺/逆 各 12 条
    assert (kinds == EdgeKind.ADJACENT_FWD).sum() == 12
    assert (kinds == EdgeKind.ADJACENT_BWD).sum() == 12
    # 12 个自环
    assert (kinds == EdgeKind.SELF_LOOP).sum() == 12
    # 飞宫四化：12 宫 × 4 化 = 最多 48 条（若全部化出星都出现）
    fly_total = sum((kinds == k).sum() for k in (
        EdgeKind.FLY_LU, EdgeKind.FLY_QUAN, EdgeKind.FLY_KE, EdgeKind.FLY_JI
    ))
    assert 0 < fly_total <= 48


def test_graph_node_feature_nonzero():
    """命盘节点特征应非全 0（至少有主星 presence 或 palace_onehot）。"""
    chart = parse_wenmo_md(DATA / "fang.md")
    g = encode_graph(chart)
    for i in range(12):
        assert g.node_features[i].sum() > 0


def test_graph_same_subject_same_encoding():
    """同一命盘两次编码应完全一致（纯函数）。"""
    chart = parse_wenmo_md(DATA / "yan.md")
    g1 = encode_graph(chart)
    g2 = encode_graph(chart)
    assert np.allclose(g1.node_features, g2.node_features)
    assert np.array_equal(g1.edge_index, g2.edge_index)
