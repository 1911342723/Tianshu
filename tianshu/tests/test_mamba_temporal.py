"""Mamba 时序头测试。"""
from __future__ import annotations

import torch

from tianshu.models.mamba_temporal import (
    MambaTemporalHead,
    MambaTemporalConfig,
    SelectiveSSM,
    MambaBlock,
    build_temporal_features_from_chart,
    TEMPORAL_STEP_DIM,
)
from tianshu.ziwei import BirthSpec, compute_chart


def test_selective_ssm_shapes():
    ssm = SelectiveSSM(d_model=32, d_state=8, dt_rank=4)
    x = torch.randn(2, 20, 32)
    y = ssm(x)
    assert y.shape == (2, 20, 32)


def test_mamba_block_residual():
    block = MambaBlock(d_model=32, d_state=8, d_conv=4, expand=2, dt_rank=4, dropout=0.0)
    block.eval()
    x = torch.randn(2, 10, 32)
    y = block(x)
    assert y.shape == x.shape
    # 残差连接意味着输出不应全为零
    assert y.abs().sum() > 0


def test_mamba_temporal_head_forward():
    cfg = MambaTemporalConfig(hidden_dim=32, d_state=8, num_layers=2, num_event_types=8, static_dim=64)
    model = MambaTemporalHead(cfg)
    B, L = 4, 120
    x = torch.randn(B, L, TEMPORAL_STEP_DIM)
    static = torch.randn(B, cfg.static_dim)
    out = model(x, static)
    assert out["logits"].shape == (B, L, cfg.num_event_types)
    assert out["hidden"].shape == (B, L, cfg.hidden_dim)


def test_mamba_temporal_head_no_static():
    cfg = MambaTemporalConfig(hidden_dim=32, d_state=8, num_layers=1, num_event_types=4)
    model = MambaTemporalHead(cfg)
    x = torch.randn(2, 50, TEMPORAL_STEP_DIM)
    out = model(x, static_context=None)
    assert out["logits"].shape == (2, 50, 4)


def test_mamba_backward():
    cfg = MambaTemporalConfig(hidden_dim=32, d_state=8, num_layers=2, num_event_types=8)
    model = MambaTemporalHead(cfg)
    x = torch.randn(2, 20, TEMPORAL_STEP_DIM)
    out = model(x)
    loss = out["logits"].sum()
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters() if p.requires_grad
    )
    assert has_grad, "No gradients received"


def test_build_temporal_features_from_chart():
    spec = BirthSpec(
        year_stem="癸", year_branch="未",
        lunar_month=4, lunar_day=30,
        hour_branch="寅", gender="男",
    )
    chart = compute_chart(spec, subject_id="yan", birth_year_gregorian=2003)
    temporal = build_temporal_features_from_chart(chart)
    assert temporal.shape[1] == TEMPORAL_STEP_DIM
    assert temporal.shape[0] == 120  # 12 大限 × 10 流年
    # 每步应有非零特征
    assert (temporal.sum(dim=-1) > 0).all()


def test_build_temporal_features_no_periods():
    """没有大限数据时应返回 (1, dim) 的零张量。"""
    spec = BirthSpec(
        year_stem="癸", year_branch="未",
        lunar_month=4, lunar_day=30,
        hour_branch="寅", gender="男",
    )
    chart = compute_chart(spec, subject_id="test")  # 不传 birth_year → 无大限
    temporal = build_temporal_features_from_chart(chart)
    assert temporal.shape == (1, TEMPORAL_STEP_DIM)


def test_mamba_causal():
    """验证因果性：修改未来步不影响过去步的输出。"""
    cfg = MambaTemporalConfig(hidden_dim=32, d_state=8, num_layers=1, dropout=0.0)
    model = MambaTemporalHead(cfg)
    model.eval()

    x = torch.randn(1, 20, TEMPORAL_STEP_DIM)
    with torch.no_grad():
        out1 = model(x)["hidden"]

    # 修改第 15 步之后的输入
    x2 = x.clone()
    x2[:, 15:] = torch.randn_like(x2[:, 15:])
    with torch.no_grad():
        out2 = model(x2)["hidden"]

    # 前 15 步应该完全一致（因果性）
    assert torch.allclose(out1[:, :15], out2[:, :15], atol=1e-5)


def test_param_count():
    cfg = MambaTemporalConfig()
    model = MambaTemporalHead(cfg)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1e3 < n < 5e6, f"Unexpected param count: {n}"
