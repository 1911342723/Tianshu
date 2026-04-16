"""Attention 可视化模块测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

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
)
from tianshu.priors import encode_graph
from tianshu.ziwei import parse_wenmo_md

DATA = Path(__file__).parents[1] / "data" / "raw"


def _make_batch():
    yan = parse_wenmo_md(DATA / "yan.md", subject_id="yan")
    fang = parse_wenmo_md(DATA / "fang.md", subject_id="fang")
    charts = [yan, fang]
    graphs = [encode_graph(c) for c in charts]
    return charts, graphs


def test_attention_extractor_captures():
    """AttentionExtractor 应该捕获每层的 attention 权重。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg)
    model.eval()
    batch = collate_charts(charts, graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)

    captures = extractor.get_captures()
    assert len(captures) == 1
    capture = captures[0]
    # 应该有 gnn_layers 层的 attention
    assert len(capture.layer_attentions) == cfg.gnn_layers
    # 每层 attention shape = (E, H)
    for alpha in capture.layer_attentions:
        assert alpha.dim() == 2
        assert alpha.size(1) == cfg.gnn_heads
    # edge_index 应该被记录
    assert capture.edge_index is not None


def test_attention_to_palace_matrix():
    """attention_to_palace_matrix 应返回 (12, 12) 矩阵。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg)
    model.eval()
    batch = collate_charts(charts, graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)

    capture = extractor.get_captures()[0]
    matrix = attention_to_palace_matrix(capture, layer_idx=-1, sample_idx=0)
    assert matrix.shape == (12, 12)
    # 每行应该有非零值（每个节点至少有自环）
    for i in range(12):
        assert matrix[i].sum() > 0
    # 对角线应该有值（自环）
    assert matrix.diagonal().sum() > 0


def test_attention_matrix_per_head():
    """不同 head 的 attention 矩阵应该不同。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=4, dropout=0.0)
    model = TianShuModel(cfg)
    model.eval()
    batch = collate_charts(charts, graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)

    capture = extractor.get_captures()[0]
    mat_h0 = attention_to_palace_matrix(capture, layer_idx=-1, head_idx=0)
    mat_h1 = attention_to_palace_matrix(capture, layer_idx=-1, head_idx=1)
    # 不同 head 的矩阵不应完全相同
    assert not np.allclose(mat_h0, mat_h1)


def test_structure_alignment():
    """analyze_structure_alignment 应返回合理的结构对齐度。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg)
    model.eval()
    batch = collate_charts(charts, graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)

    capture = extractor.get_captures()[0]
    alignment = analyze_structure_alignment(capture, layer_idx=-1, sample_idx=0)

    # 所有注意力值应该是非负的
    assert alignment.opposite_attention >= 0
    assert alignment.trine_attention >= 0
    assert alignment.adjacent_attention >= 0
    assert alignment.self_loop_attention >= 0
    # ratio 应该是正数
    assert alignment.opposite_vs_adjacent_ratio > 0
    assert alignment.trine_vs_adjacent_ratio > 0


def test_extract_and_analyze():
    """extract_and_analyze 一键接口应正常工作。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg)
    batch = collate_charts(charts, graphs, device="cpu")

    result = extract_and_analyze(model, batch, chart=charts[0], sample_idx=0)
    assert len(result["matrices"]) == cfg.gnn_layers
    assert len(result["alignments"]) == cfg.gnn_layers
    assert result["capture"] is not None
    for mat in result["matrices"]:
        assert mat.shape == (12, 12)


def test_different_samples_different_attention():
    """batch 中不同样本的 attention 矩阵应该不同。"""
    charts, graphs = _make_batch()
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg)
    model.eval()
    batch = collate_charts(charts, graphs, device="cpu")

    extractor = AttentionExtractor(model.gnn)
    with extractor:
        with torch.no_grad():
            model(batch)

    capture = extractor.get_captures()[0]
    mat_0 = attention_to_palace_matrix(capture, layer_idx=-1, sample_idx=0)
    mat_1 = attention_to_palace_matrix(capture, layer_idx=-1, sample_idx=1)
    # 颜和方的命盘不同，attention 应该不同
    assert not np.allclose(mat_0, mat_1)
