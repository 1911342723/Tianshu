"""FT-Transformer baseline：基于扁平向量的对照组。

参考：Gorishniy et al. 2021 "Revisiting Deep Learning Models for Tabular Data"
思路：把每个特征当一个 token，加 CLS token，过 Transformer，从 CLS 做预测。

作用：回答"GNN 的图结构先验真的带来收益吗？"
  - 若 FT-Trans 达到与 GAT 相当的性能 → 结构先验用处不大
  - 若 GAT 显著更好 → 我们的 12 宫图先验有价值

为了简洁，我们把**每宫特征向量**（而不是每个 scalar）当一个 token，
得到 12+1 个 token，计算量很小。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from tianshu.models.palace_encoder import PalaceEncoder
from tianshu.models.star_embedding import StarEmbedding
from tianshu.models.tianshu_model import TianShuBatch, TianShuConfig
from tianshu.ziwei.schema import PalaceName


@dataclass
class FTTransformerConfig:
    star_dim: int = 32
    palace_hidden: int = 64
    trans_hidden: int = 128
    trans_layers: int = 2
    trans_heads: int = 4
    num_domains: int = 12
    labels_per_domain: int = 8
    dropout: float = 0.1


class FTTransformer(nn.Module):
    """纯 Transformer baseline（无图结构）。"""

    def __init__(self, cfg: FTTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.star_emb = StarEmbedding(14, 14, cfg.star_dim)
        self.palace_encoder = PalaceEncoder(
            star_emb=self.star_emb,
            hidden_dim=cfg.palace_hidden,
            dropout=cfg.dropout,
        )
        # 把 palace_hidden 投影到 trans_hidden，加位置嵌入
        self.proj = nn.Linear(cfg.palace_hidden, cfg.trans_hidden)
        self.pos_emb = nn.Parameter(torch.randn(12, cfg.trans_hidden) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.trans_hidden) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.trans_hidden,
            nhead=cfg.trans_heads,
            dim_feedforward=cfg.trans_hidden * 2,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.trans_layers)

        # 每 domain 一个 head。用 CLS + 该宫 token 做输入
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cfg.trans_hidden * 2, cfg.trans_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.trans_hidden, cfg.labels_per_domain),
            )
            for _ in range(cfg.num_domains)
        ])

    def forward(self, batch: TianShuBatch) -> dict[str, torch.Tensor]:
        palace_vecs = self.palace_encoder(
            batch.main_presence,
            batch.main_brightness,
            batch.main_sihua,
            batch.aux_presence,
            batch.flags,
            batch.stem_onehot,
        )  # (B, 12, palace_hidden) —— 按地支顺序
        B = palace_vecs.size(0)

        tokens = self.proj(palace_vecs) + self.pos_emb.unsqueeze(0)  # (B, 12, H)
        cls = self.cls_token.expand(B, -1, -1)                      # (B, 1, H)
        x = torch.cat([cls, tokens], dim=1)                         # (B, 13, H)
        x = self.encoder(x)
        cls_out = x[:, 0]                                            # (B, H)
        palace_out_by_branch = x[:, 1:]                             # (B, 12, H) 地支序

        # gather 到宫名序
        H = palace_out_by_branch.size(-1)
        idx = batch.palace_branch_idx.unsqueeze(-1).expand(-1, -1, H)
        palace_out_by_name = palace_out_by_branch.gather(1, idx)     # (B, 12, H)

        outputs: dict[str, torch.Tensor] = {}
        for d_idx, head in enumerate(self.heads):
            pal_h = palace_out_by_name[:, d_idx]
            feat = torch.cat([pal_h, cls_out], dim=-1)
            outputs[f"domain_{d_idx}"] = head(feat)

        outputs["logits"] = torch.stack(
            [outputs[f"domain_{d}"] for d in range(self.cfg.num_domains)],
            dim=1,
        )
        return outputs


class FlatMLP(nn.Module):
    """最朴素的 baseline：扁平向量 → MLP。

    用于回答"是否连 feature engineering 都不需要就能达到合理水平？"
    """

    def __init__(
        self,
        flat_dim: int,
        hidden: int = 256,
        depth: int = 3,
        num_domains: int = 12,
        labels_per_domain: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_domains = num_domains
        self.labels_per_domain = labels_per_domain

        layers: list[nn.Module] = [nn.Linear(flat_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, num_domains * labels_per_domain)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: (B, flat_dim)."""
        h = self.body(x)
        logits = self.head(h).view(-1, self.num_domains, self.labels_per_domain)
        out = {"logits": logits}
        for d in range(self.num_domains):
            out[f"domain_{d}"] = logits[:, d]
        return out
