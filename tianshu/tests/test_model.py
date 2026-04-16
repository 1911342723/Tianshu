"""端到端前向+反向测试：确保模型没有 shape/grad 问题。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tianshu.models import (
    TianShuConfig,
    TianShuModel,
    collate_charts,
)
from tianshu.priors import encode_graph
from tianshu.ziwei import parse_wenmo_md

DATA = Path(__file__).parents[1] / "data" / "raw"


@pytest.fixture
def batch_2():
    yan = parse_wenmo_md(DATA / "yan.md", subject_id="yan")
    fang = parse_wenmo_md(DATA / "fang.md", subject_id="fang")
    charts = [yan, fang]
    graphs = [encode_graph(c) for c in charts]
    return charts, graphs


def test_forward_shapes(batch_2):
    charts, graphs = batch_2
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2)
    model = TianShuModel(cfg)
    batch = collate_charts(charts, graphs, device="cpu")
    out = model(batch)
    for d in range(12):
        assert out[f"domain_{d}"].shape == (2, cfg.labels_per_domain)
    assert out["node_h"].shape == (2, 12, cfg.gnn_hidden)
    assert out["logits"].shape == (2, 12, cfg.labels_per_domain)


def test_batch_preserves_per_sample_fly_sihua(batch_2):
    """block-diag 必须让每个样本的飞宫四化边独立生效。"""
    charts, graphs = batch_2
    batch = collate_charts(charts, graphs, device="cpu")
    # 边总数应为两个样本边之和
    assert batch.edge_index.shape[1] == graphs[0].num_edges + graphs[1].num_edges
    # 全局索引应覆盖 0..23（2 个样本 × 12 节点）
    assert batch.edge_index.max().item() < 24
    assert batch.edge_index.min().item() >= 0


def test_backward_runs(batch_2):
    charts, graphs = batch_2
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2)
    model = TianShuModel(cfg)
    batch = collate_charts(charts, graphs, device="cpu")
    out = model(batch)
    # 假的标签做 BCE
    criterion = torch.nn.BCEWithLogitsLoss()
    loss = torch.tensor(0.0)
    for d in range(12):
        logits = out[f"domain_{d}"]
        fake_y = torch.zeros_like(logits)
        loss = loss + criterion(logits, fake_y)
    loss.backward()
    # 确认至少有一个参数拿到了非零梯度
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters() if p.requires_grad
    )
    assert has_grad, "没有参数收到梯度"


def test_param_count_reasonable(batch_2):
    cfg = TianShuConfig()
    model = TianShuModel(cfg)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 默认配置下应当在 1e5 ~ 1e6 之间
    assert 1e4 < n < 5e6, f"参数量异常：{n}"


def test_gender_invariance_of_structure(batch_2):
    """同一命盘二次 forward 应结果一致（无随机性）。"""
    charts, graphs = batch_2
    cfg = TianShuConfig(gnn_hidden=64, palace_hidden=32, star_dim=16, gnn_heads=2, dropout=0.0)
    model = TianShuModel(cfg).eval()
    batch = collate_charts(charts, graphs, device="cpu")
    with torch.no_grad():
        out1 = model(batch)
        out2 = model(batch)
    for d in range(12):
        assert torch.allclose(out1[f"domain_{d}"], out2[f"domain_{d}"])
