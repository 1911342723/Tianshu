"""多标签分类评估指标。

每个 (domain, label) 单独算 AUC / AP / 命中率；
再按宏平均聚合。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class LabelMetric:
    domain: int
    label: int
    auc: float
    ap: float
    base_rate: float
    pred_rate: float
    n_pos: int


def evaluate_multilabel(
    logits: np.ndarray,   # (N, D, L)
    targets: np.ndarray,  # (N, D, L) 0/1
    threshold: float = 0.5,
    focus_mask: np.ndarray | None = None,  # (D, L) bool; 若给出仅评估 True 的 cell
) -> tuple[list[LabelMetric], dict[str, float]]:
    """返回逐 (domain, label) 的指标 + 宏平均摘要。

    focus_mask 用于在合成数据实验中只评估被规则覆盖的 cell，
    避免纯噪声 cell 稀释指标。
    """
    assert logits.shape == targets.shape
    N, D, L = logits.shape
    probs = 1.0 / (1.0 + np.exp(-logits))

    per: list[LabelMetric] = []
    aucs: list[float] = []
    aps: list[float] = []
    for d in range(D):
        for l in range(L):
            if focus_mask is not None and not focus_mask[d, l]:
                continue
            y = targets[:, d, l]
            p = probs[:, d, l]
            n_pos = int(y.sum())
            if n_pos == 0 or n_pos == N:
                continue
            auc = float(roc_auc_score(y, p))
            ap = float(average_precision_score(y, p))
            per.append(
                LabelMetric(
                    domain=d, label=l,
                    auc=auc, ap=ap,
                    base_rate=float(y.mean()),
                    pred_rate=float((p > threshold).mean()),
                    n_pos=n_pos,
                )
            )
            aucs.append(auc)
            aps.append(ap)

    summary = {
        "num_labels": float(len(per)),
        "macro_auc": float(np.mean(aucs)) if aucs else 0.0,
        "macro_ap": float(np.mean(aps)) if aps else 0.0,
        "num_samples": float(N),
    }
    return per, summary
