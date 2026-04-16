"""扁平向量编码器：Chart -> np.ndarray

设计：
  维度 = 12宫 × (14主星存在性 + 4化强度 + 辅星存在性聚合 + 庙旺总分)
        + 全局特征（生年干支、五行局、身宫位置）

这个编码用于：
  - baseline 线性回归/MLP 预测
  - 作为"先验嵌入"与神经模型的其他特征拼接
  - RQ5 的聚类分析（命盘 -> 向量 -> PCA -> 聚类）
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from tianshu.ziwei.constants import (
    EARTHLY_BRANCHES,
    HEAVENLY_STEMS,
    MAIN_STARS,
    TWELVE_PALACES,
)
from tianshu.ziwei.schema import Chart, PalaceName, SihuaType


# 每个宫的特征维数
#   14 主星存在性（0/1）
#   4 化强度（+1 per sihua 累加）
#   6 吉煞辅星聚合（左辅、右弼、文昌、文曲、天魁、天钺）
#   6 凶煞辅星聚合（擎羊、陀罗、火星、铃星、地空、地劫）
#   1 主星庙旺总分
PER_PALACE_DIM = 14 + 4 + 6 + 6 + 1  # = 31

PALACE_COUNT = 12
NUM_PALACE_FEATS = PALACE_COUNT * PER_PALACE_DIM  # = 372

AUX_LUCKY = ("左辅", "右弼", "文昌", "文曲", "天魁", "天钺")
AUX_HARM = ("擎羊", "陀罗", "火星", "铃星", "地空", "地劫")


def _build_feature_names() -> list[str]:
    names: list[str] = []
    for p_name in TWELVE_PALACES:
        for star in MAIN_STARS:
            names.append(f"{p_name}.main.{star}")
        for sh in ("禄", "权", "科", "忌"):
            names.append(f"{p_name}.sihua.{sh}")
        for aux in AUX_LUCKY:
            names.append(f"{p_name}.lucky.{aux}")
        for aux in AUX_HARM:
            names.append(f"{p_name}.harm.{aux}")
        names.append(f"{p_name}.brightness_sum")
    # 全局
    names.append("meta.gender_male")
    for stem in HEAVENLY_STEMS:
        names.append(f"meta.year_stem.{stem}")
    for br in EARTHLY_BRANCHES:
        names.append(f"meta.year_branch.{br}")
    for br in EARTHLY_BRANCHES:
        names.append(f"meta.body_branch.{br}")
    # 五行局数 one-hot
    for ju in ("水二局", "木三局", "金四局", "土五局", "火六局"):
        names.append(f"meta.wuxing_ju.{ju}")
    return names


FLAT_FEATURE_NAMES: list[str] = _build_feature_names()
FLAT_DIM: int = len(FLAT_FEATURE_NAMES)


def encode_flat(chart: Chart) -> np.ndarray:
    """Chart -> 定长向量。"""
    x = np.zeros(FLAT_DIM, dtype=np.float32)

    # 找到每个特征的 index（用一次小型 dict 加速）
    index = {n: i for i, n in enumerate(FLAT_FEATURE_NAMES)}

    # 宫位特征
    for p_name in TWELVE_PALACES:
        try:
            palace = chart.palace_by_name(p_name)
        except KeyError:
            continue

        # 主星存在性与庙旺总分
        brightness_sum = 0.0
        for star in MAIN_STARS:
            if palace.has_star(star):
                x[index[f"{p_name}.main.{star}"]] = 1.0
            s = palace.find_star(star)
            if s is not None:
                brightness_sum += s.brightness_score()
        x[index[f"{p_name}.brightness_sum"]] = brightness_sum

        # 四化强度（累加：对宫中每颗星的每个四化 +1）
        for star in palace.all_stars:
            for sh in star.sihua:
                key = f"{p_name}.sihua.{sh.type.value}"
                if key in index:
                    x[index[key]] += 1.0

        # 六吉、六煞
        for aux in AUX_LUCKY:
            if palace.has_star(aux):
                x[index[f"{p_name}.lucky.{aux}"]] = 1.0
        for aux in AUX_HARM:
            if palace.has_star(aux):
                x[index[f"{p_name}.harm.{aux}"]] = 1.0

    # 全局元特征
    x[index["meta.gender_male"]] = 1.0 if chart.birth.gender == "男" else 0.0
    if chart.year_stem:
        key = f"meta.year_stem.{chart.year_stem}"
        if key in index:
            x[index[key]] = 1.0
    if chart.year_branch:
        key = f"meta.year_branch.{chart.year_branch}"
        if key in index:
            x[index[key]] = 1.0
    if chart.birth.body_palace_branch:
        key = f"meta.body_branch.{chart.birth.body_palace_branch}"
        if key in index:
            x[index[key]] = 1.0
    if chart.birth.wuxing_ju:
        key = f"meta.wuxing_ju.{chart.birth.wuxing_ju}"
        if key in index:
            x[index[key]] = 1.0

    return x
