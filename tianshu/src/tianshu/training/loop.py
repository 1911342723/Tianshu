"""训练循环（模型无关）。

支持两类模型：
  - "graph" 类（TianShuModel / FTTransformer）：forward(tbatch) -> {"logits": (B, D, L)}
  - "flat"  类（FlatMLP）：forward(flat_vec) -> {"logits": (B, D, L)}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import torch
from torch import nn

from tianshu.evaluation.metrics import evaluate_multilabel
from tianshu.training.dataset import make_dataloader, ChartDataset


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    log_every: int = 5
    model_kind: Literal["graph", "flat"] = "graph"
    quiet: bool = False
    pos_weight: Optional[float] = None      # >1 会放大正样本损失（缓解类别不平衡）
    focus_mask: Optional[np.ndarray] = None  # (D, L) bool，仅评估这些 cell


def _forward_model(model: nn.Module, batch: dict, kind: str) -> torch.Tensor:
    if kind == "graph":
        out = model(batch["tbatch"])
    else:
        out = model(batch["flat"])
    return out["logits"]


def train_model(
    model: nn.Module,
    train_ds: ChartDataset,
    val_ds: ChartDataset,
    cfg: TrainConfig,
) -> dict:
    device = torch.device(cfg.device)
    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.pos_weight is not None:
        pw = torch.tensor(cfg.pos_weight, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        criterion = nn.BCEWithLogitsLoss()

    train_dl = make_dataloader(train_ds, cfg.batch_size, shuffle=True, device=cfg.device)
    val_dl = make_dataloader(val_ds, cfg.batch_size, shuffle=False, device=cfg.device)

    history: list[dict] = []
    best = {"macro_auc": 0.0, "epoch": -1}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch in train_dl:
            logits = _forward_model(model, batch, cfg.model_kind)
            loss = criterion(logits, batch["labels"])
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= max(n_batches, 1)

        val_summary, _ = evaluate_model(model, val_ds, cfg)
        history.append({"epoch": epoch, "train_loss": train_loss, **val_summary})
        if val_summary["macro_auc"] > best["macro_auc"]:
            best = {"macro_auc": val_summary["macro_auc"],
                    "macro_ap": val_summary["macro_ap"],
                    "epoch": epoch}

        if not cfg.quiet and (epoch % cfg.log_every == 0 or epoch == 1 or epoch == cfg.epochs):
            print(
                f"  epoch {epoch:3d} | train_loss={train_loss:.4f} "
                f"| val_auc={val_summary['macro_auc']:.4f} "
                f"| val_ap={val_summary['macro_ap']:.4f} "
                f"| #labels={int(val_summary['num_labels'])}"
            )

    return {"history": history, "best": best}


def evaluate_model(
    model: nn.Module,
    ds: ChartDataset,
    cfg: TrainConfig,
) -> tuple[dict, list]:
    device = torch.device(cfg.device)
    model = model.to(device).eval()
    dl = make_dataloader(ds, cfg.batch_size, shuffle=False, device=cfg.device)
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in dl:
            logits = _forward_model(model, batch, cfg.model_kind)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())
    L = np.concatenate(all_logits, axis=0)
    Y = np.concatenate(all_labels, axis=0)
    per_label, summary = evaluate_multilabel(L, Y, focus_mask=cfg.focus_mask)
    return summary, per_label
