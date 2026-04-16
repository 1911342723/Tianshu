"""Dataset + DataLoader：统一封装命盘、图、扁平向量、标签。"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tianshu.models.collate import collate_charts
from tianshu.models.tianshu_model import TianShuBatch
from tianshu.priors import encode_flat, encode_graph
from tianshu.priors.graph_encoder import ChartGraph
from tianshu.ziwei.schema import Chart


class ChartDataset(Dataset):
    """一个样本 = (Chart, ChartGraph, flat_vec, labels)。"""

    def __init__(
        self,
        charts: Sequence[Chart],
        labels: np.ndarray,  # (N, D, L)
    ) -> None:
        self.charts = list(charts)
        self.labels = labels.astype(np.float32)
        self.graphs: list[ChartGraph] = [encode_graph(c) for c in self.charts]
        self.flats: np.ndarray = np.stack(
            [encode_flat(c).astype(np.float32) for c in self.charts], axis=0
        )

    def __len__(self) -> int:
        return len(self.charts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "chart": self.charts[idx],
            "graph": self.graphs[idx],
            "flat": self.flats[idx],
            "labels": self.labels[idx],
        }


def _batch_collate(batch: list[dict], device: str = "cpu") -> dict:
    charts = [b["chart"] for b in batch]
    graphs = [b["graph"] for b in batch]
    flats = torch.from_numpy(np.stack([b["flat"] for b in batch], axis=0)).to(device)
    labels = torch.from_numpy(np.stack([b["labels"] for b in batch], axis=0)).to(device)
    tbatch: TianShuBatch = collate_charts(charts, graphs, device=device)
    return {"tbatch": tbatch, "flat": flats, "labels": labels}


def make_dataloader(
    dataset: ChartDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    device: str = "cpu",
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: _batch_collate(b, device=device),
        num_workers=0,  # Chart 是 pydantic 对象，多 worker 序列化成本高；单 worker 足够
    )
