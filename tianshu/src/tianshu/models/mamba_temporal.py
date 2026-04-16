"""Mamba 时序头：把大限流年（120 步）纳入模型。

设计思路：
  紫微斗数的大限流年是一条 120 年的时间轨迹：
    12 大限 × 10 流年 = 120 步
  每一步有：
    - 大限宫位（决定 10 年运势基调）
    - 流年宫位（决定当年运势）
    - 大限四化（4 颗星的化禄/权/科/忌）
    - 流年四化（4 颗星的化禄/权/科/忌）

  传统 Transformer 处理 120 步没问题，但 Mamba (S6) 的优势在于：
    1. 线性复杂度 O(L) vs O(L²)
    2. 天然的因果建模（状态递推）
    3. 选择性机制让模型学会"哪些年份的事件更重要"

  实现：纯 PyTorch 的 Selective SSM，不依赖 mamba-ssm CUDA 包。
  核心公式：
    x_t = A_t * x_{t-1} + B_t * u_t     (状态递推)
    y_t = C_t * x_t + D * u_t            (输出)
  其中 A_t, B_t, C_t 是输入依赖的（selective），这是 Mamba 的关键创新。

Phase 2 用途：
  - 预测"第 N 大限/流年会发生什么事件"
  - 把时序特征与命盘静态特征融合，做更精准的人生轨迹建模
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


# ==================================================================
# 时序输入编码
# ==================================================================
@dataclass
class TemporalStep:
    """单个时间步的特征描述（用于文档，实际输入是 tensor）。

    每步特征维度 = palace_onehot(12) + sihua_vec(14*4=56) + age_norm(1) + period_idx(1)
                 = 70
    """
    pass


TEMPORAL_STEP_DIM = 70  # 12 + 56 + 1 + 1


class TemporalEncoder(nn.Module):
    """把大限流年序列编码成 (B, L, D) 的特征序列。

    输入：原始时序特征 (B, L, temporal_step_dim)
    输出：投影后的特征 (B, L, hidden_dim)
    """

    def __init__(self, input_dim: int = TEMPORAL_STEP_DIM, hidden_dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 可学习的位置编码（最多 120 步）
        self.pos_emb = nn.Parameter(torch.randn(120, hidden_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, input_dim) -> (B, L, hidden_dim)"""
        L = x.size(1)
        return self.proj(x) + self.pos_emb[:L].unsqueeze(0)


# ==================================================================
# Selective SSM (Mamba core) — 纯 PyTorch 实现
# ==================================================================
class SelectiveSSM(nn.Module):
    """Selective State Space Model (S6) 的纯 PyTorch 实现。

    与标准 S4 的区别：A, B, C 矩阵是输入依赖的（通过线性投影生成），
    这让模型能"选择性地"记住或遗忘信息。

    参数：
        d_model: 输入/输出维度
        d_state: SSM 隐状态维度（N in paper）
        dt_rank: Δ 参数的低秩投影维度
    """

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        dt_rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank

        # 输入投影：生成 B, C, Δ
        # B: (d_state,)  C: (d_state,)  dt: (dt_rank,)
        self.x_proj = nn.Linear(d_model, dt_rank + d_state * 2, bias=False)

        # Δ 从低秩投影恢复到 d_model
        self.dt_proj = nn.Linear(dt_rank, d_model, bias=True)

        # A 参数（对角化，用 log 参数化保证稳定性）
        # 初始化为 HiPPO 矩阵的对角近似
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_model, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D 参数（skip connection）
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u: (B, L, d_model) 输入序列

        Returns:
            y: (B, L, d_model) 输出序列
        """
        B_batch, L, D = u.shape
        N = self.d_state

        # 1. 输入依赖的参数
        x_dbl = self.x_proj(u)  # (B, L, dt_rank + 2*N)
        dt_x = x_dbl[..., :self.dt_rank]
        B_x = x_dbl[..., self.dt_rank:self.dt_rank + N]
        C_x = x_dbl[..., self.dt_rank + N:]

        # 2. Δ（离散化步长）
        dt = F.softplus(self.dt_proj(dt_x))  # (B, L, D), 保证正数

        # 3. A 矩阵（对角，负数保证稳定）
        A = -torch.exp(self.A_log)  # (D, N)

        # 4. 离散化：A_bar = exp(Δ * A), B_bar = Δ * B
        # dt: (B, L, D) -> (B, L, D, 1)
        # A: (D, N) -> (1, 1, D, N)
        dt_A = dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)  # (B, L, D, N)
        A_bar = torch.exp(dt_A)  # (B, L, D, N)
        # B_bar = dt * B_x (broadcast)
        # dt: (B, L, D), B_x: (B, L, N) -> (B, L, D, N)
        B_bar = dt.unsqueeze(-1) * B_x.unsqueeze(-2).expand(-1, -1, D, -1)

        # 5. 顺序扫描（sequential scan）
        # 状态 h: (B, D, N)
        h = torch.zeros(B_batch, D, N, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(L):
            # h = A_bar * h + B_bar * u
            h = A_bar[:, t] * h + B_bar[:, t] * u[:, t, :].unsqueeze(-1)
            # y = C * h + D * u
            y_t = (C_x[:, t].unsqueeze(1) * h).sum(dim=-1)  # (B, D)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D)
        y = y + u * self.D.unsqueeze(0).unsqueeze(0)  # skip connection
        return y


# ==================================================================
# Mamba Block（SSM + Conv + Gate）
# ==================================================================
class MambaBlock(nn.Module):
    """单个 Mamba block：Conv1d → SSM → Gate。

    结构：
        u → Linear(expand) → [Conv1d → SiLU → SSM] ⊗ [SiLU gate] → Linear(project)
    """

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True,
        )
        self.ssm = SelectiveSSM(d_model=d_inner, d_state=d_state, dt_rank=dt_rank)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) -> (B, L, d_model)"""
        residual = x
        x = self.norm(x)

        # 分成两路：一路过 conv+ssm，一路做 gate
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        # Conv1d（因果：截断未来）
        x_conv = x_branch.transpose(1, 2)  # (B, D_inner, L)
        x_conv = self.conv1d(x_conv)[..., :x.size(1)]  # 因果截断
        x_conv = F.silu(x_conv).transpose(1, 2)  # (B, L, D_inner)

        # SSM
        x_ssm = self.ssm(x_conv)

        # Gate
        y = x_ssm * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)

        return y + residual


# ==================================================================
# MambaTemporalHead：完整的时序预测头
# ==================================================================
@dataclass
class MambaTemporalConfig:
    """Mamba 时序头配置。"""
    temporal_input_dim: int = TEMPORAL_STEP_DIM  # 每步原始特征维度
    hidden_dim: int = 64          # Mamba 隐藏维度
    d_state: int = 16             # SSM 状态维度
    d_conv: int = 4               # 因果卷积核大小
    expand: int = 2               # 内部扩展倍数
    dt_rank: int = 8              # Δ 低秩维度
    num_layers: int = 2           # Mamba block 层数
    max_steps: int = 120          # 最大时间步（12大限×10流年）
    num_event_types: int = 8      # 每步预测的事件类型数
    static_dim: int = 128         # 静态命盘特征维度（来自 GAT）
    dropout: float = 0.1


class MambaTemporalHead(nn.Module):
    """Mamba 时序预测头。

    输入：
        temporal_features: (B, L, temporal_input_dim) 大限流年序列
        static_context: (B, static_dim) 命盘静态特征（可选，来自 GAT 的全局池化）

    输出：
        logits: (B, L, num_event_types) 每步的事件预测
        hidden: (B, L, hidden_dim) 每步的隐藏状态（可用于下游分析）
    """

    def __init__(self, cfg: MambaTemporalConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # 时序编码
        self.temporal_encoder = TemporalEncoder(
            input_dim=cfg.temporal_input_dim,
            hidden_dim=cfg.hidden_dim,
        )

        # 静态特征融合（如果提供）
        self.static_proj = nn.Linear(cfg.static_dim, cfg.hidden_dim)

        # Mamba blocks
        self.blocks = nn.ModuleList([
            MambaBlock(
                d_model=cfg.hidden_dim,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                expand=cfg.expand,
                dt_rank=cfg.dt_rank,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_layers)
        ])

        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

        # 预测头
        self.event_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_event_types),
        )

    def forward(
        self,
        temporal_features: torch.Tensor,
        static_context: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            temporal_features: (B, L, temporal_input_dim)
            static_context: (B, static_dim) 可选

        Returns:
            dict with:
                "logits": (B, L, num_event_types)
                "hidden": (B, L, hidden_dim)
        """
        # 编码时序
        h = self.temporal_encoder(temporal_features)  # (B, L, hidden_dim)

        # 融合静态特征（加到每一步上）
        if static_context is not None:
            static_h = self.static_proj(static_context)  # (B, hidden_dim)
            h = h + static_h.unsqueeze(1)

        # Mamba blocks
        for block in self.blocks:
            h = block(h)

        h = self.final_norm(h)

        logits = self.event_head(h)  # (B, L, num_event_types)

        return {"logits": logits, "hidden": h}


# ==================================================================
# 时序特征构造工具
# ==================================================================
def build_temporal_features_from_chart(
    chart: "Chart",  # type: ignore  # 避免循环导入
    max_steps: int = 120,
) -> torch.Tensor:
    """从 Chart 的 major_periods + flows 构造时序特征张量。

    返回 (L, TEMPORAL_STEP_DIM) 的 float32 tensor，L ≤ max_steps。
    """
    from tianshu.ziwei.constants import EARTHLY_BRANCHES, MAIN_STARS, SIHUA_BY_STEM
    from tianshu.ziwei.schema import SihuaType

    _BI = {b: i for i, b in enumerate(EARTHLY_BRANCHES)}
    _SI = {s: i for i, s in enumerate(MAIN_STARS)}
    _SIHUA_ORDER = [SihuaType.LU, SihuaType.QUAN, SihuaType.KE, SihuaType.JI]

    steps: list[torch.Tensor] = []

    for mp in chart.major_periods:
        # 大限宫位 one-hot (12)
        mp_branch = mp.palace_ganzhi[-1]  # 取地支
        mp_palace_oh = torch.zeros(12)
        if mp_branch in _BI:
            mp_palace_oh[_BI[mp_branch]] = 1.0

        # 大限四化 (14*4 = 56)
        mp_sihua = torch.zeros(14, 4)
        for stype, star_name in mp.sihua:
            if star_name in _SI:
                si_idx = _SIHUA_ORDER.index(stype) if stype in _SIHUA_ORDER else -1
                if si_idx >= 0:
                    mp_sihua[_SI[star_name], si_idx] = 1.0

        if mp.flows:
            for flow in mp.flows:
                feat = torch.zeros(TEMPORAL_STEP_DIM)
                # 流年宫位 one-hot (12)
                fy_branch = flow.palace_ganzhi[-1]
                if fy_branch in _BI:
                    feat[_BI[fy_branch]] = 1.0
                # 流年四化 (14*4)
                fy_sihua = torch.zeros(14, 4)
                for stype, star_name in flow.sihua:
                    if star_name in _SI:
                        si_idx = _SIHUA_ORDER.index(stype) if stype in _SIHUA_ORDER else -1
                        if si_idx >= 0:
                            fy_sihua[_SI[star_name], si_idx] = 1.0
                # 合并大限+流年四化（取 max）
                combined_sihua = torch.max(mp_sihua, fy_sihua).flatten()
                feat[12:68] = combined_sihua
                # 年龄归一化 (0-1)
                feat[68] = flow.age_xu / 120.0
                # 大限序号归一化
                feat[69] = mp.index / 12.0
                steps.append(feat)
        else:
            # 没有流年数据时，每个大限生成一个步骤
            feat = torch.zeros(TEMPORAL_STEP_DIM)
            feat[:12] = mp_palace_oh
            feat[12:68] = mp_sihua.flatten()
            feat[68] = mp.start_age_xu / 120.0
            feat[69] = mp.index / 12.0
            steps.append(feat)

        if len(steps) >= max_steps:
            break

    if not steps:
        return torch.zeros(1, TEMPORAL_STEP_DIM)

    result = torch.stack(steps[:max_steps], dim=0)
    return result
