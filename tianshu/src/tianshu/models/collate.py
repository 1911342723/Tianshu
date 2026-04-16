"""把 ChartGraph 列表打包成 TianShuBatch（PyTorch tensors）。

使用 block-diagonal 拼接处理批内不同图，每个样本的边索引加 (i * 12) 偏移。
额外提供 palace_branch_idx：宫名 → 该样本中该宫所在地支索引，供头部对齐用。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from tianshu.models.tianshu_model import TianShuBatch
from tianshu.priors.graph_encoder import ChartGraph
from tianshu.ziwei.constants import (
    AUXILIARY_STARS,
    EARTHLY_BRANCHES,
    MAIN_STARS,
)
from tianshu.ziwei.schema import Chart, PalaceName, SihuaType

_MAIN_STAR_IDX = {s: i for i, s in enumerate(MAIN_STARS)}
_AUX_STAR_IDX = {s: i for i, s in enumerate(AUXILIARY_STARS)}
_SIHUA_IDX = {t: i for i, t in enumerate(SihuaType)}
_STEMS = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")
_STEM_IDX = {s: i for i, s in enumerate(_STEMS)}
_BRANCH_IDX = {b: i for i, b in enumerate(EARTHLY_BRANCHES)}
_PALACE_ORDER: list[PalaceName] = list(PalaceName)  # 12 个，固定顺序


def chart_to_tensors(chart: Chart) -> dict[str, np.ndarray]:
    """从 Chart 抽取 Phase 1 模型所需的结构化分量（按地支顺序索引）。"""
    main_presence = np.zeros((12, 14), dtype=np.float32)
    main_brightness = np.zeros((12, 14), dtype=np.float32)
    main_sihua = np.zeros((12, 14, 4), dtype=np.float32)
    aux_presence = np.zeros((12, 14), dtype=np.float32)
    flags = np.zeros((12, 4), dtype=np.float32)
    stem_onehot = np.zeros((12, 10), dtype=np.float32)
    # 宫名 → 该宫所在地支索引（按 _PALACE_ORDER 顺序）
    palace_branch_idx = np.zeros((12,), dtype=np.int64)

    for p in chart.palaces.values():
        i = _BRANCH_IDX[p.branch]
        name_idx = _PALACE_ORDER.index(p.name)
        palace_branch_idx[name_idx] = i

        for s in p.main_stars:
            if s.name in _MAIN_STAR_IDX:
                si = _MAIN_STAR_IDX[s.name]
                main_presence[i, si] = 1.0
                main_brightness[i, si] = s.brightness_score()
                for sh in s.sihua:
                    main_sihua[i, si, _SIHUA_IDX[sh.type]] = 1.0
        for s in p.aux_stars:
            if s.name in _AUX_STAR_IDX:
                aux_presence[i, _AUX_STAR_IDX[s.name]] = 1.0
        flags[i, 0] = 1.0 if p.name == PalaceName.MING else 0.0
        flags[i, 1] = 1.0 if p.is_body_palace else 0.0
        flags[i, 2] = 1.0 if p.is_laiyin_palace else 0.0
        flags[i, 3] = 1.0 if not p.main_stars else 0.0
        if p.stem in _STEM_IDX:
            stem_onehot[i, _STEM_IDX[p.stem]] = 1.0

    return {
        "main_presence": main_presence,
        "main_brightness": main_brightness,
        "main_sihua": main_sihua,
        "aux_presence": aux_presence,
        "flags": flags,
        "stem_onehot": stem_onehot,
        "palace_branch_idx": palace_branch_idx,
    }


def collate_charts(
    charts: Sequence[Chart],
    graphs: Sequence[ChartGraph],
    device: torch.device | str = "cpu",
) -> TianShuBatch:
    """批处理：节点特征按 (B, 12, ...) 保留，图用 block-diagonal 拼接。"""
    assert len(charts) == len(graphs)
    B = len(charts)
    tensors = [chart_to_tensors(c) for c in charts]

    def stack(key: str) -> torch.Tensor:
        arr = np.stack([t[key] for t in tensors], axis=0)
        return torch.from_numpy(arr).to(device)

    edge_list: list[torch.Tensor] = []
    attr_list: list[torch.Tensor] = []
    for i, g in enumerate(graphs):
        ei = torch.from_numpy(g.edge_index).long() + i * 12  # 全局节点偏移
        ea = torch.from_numpy(g.edge_attr)
        edge_list.append(ei)
        attr_list.append(ea)
    edge_index = torch.cat(edge_list, dim=1).to(device)
    edge_attr = torch.cat(attr_list, dim=0).to(device)

    return TianShuBatch(
        main_presence=stack("main_presence"),
        main_brightness=stack("main_brightness"),
        main_sihua=stack("main_sihua"),
        aux_presence=stack("aux_presence"),
        flags=stack("flags"),
        stem_onehot=stack("stem_onehot"),
        palace_branch_idx=stack("palace_branch_idx").long(),
        edge_index=edge_index,
        edge_attr=edge_attr,
        gender=None,
    )
