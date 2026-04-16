"""合成数据生成器。

目的：随机产生 N 个合法命盘，并按**一组隐藏规则**生成事件标签。
研究价值：如果神经网络能从命盘结构中"发现"这些隐藏规则，
就证明了架构能把符号先验转化为可学习的表示——这是 Phase 1 的 sanity check。

规则形式：
  (描述, domain_name, label_idx, condition_fn, positive_prob, negative_prob)
  - condition_fn(chart) -> bool: 命盘是否满足前件
  - positive_prob: 条件成立时标签为 1 的概率
  - negative_prob: 条件不成立时标签为 1 的概率（base rate 噪声）

这样"命中率 - base rate"就是规则的真实 lift，模型应该学到。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from tianshu.ziwei import BirthSpec, Chart, compute_chart
from tianshu.ziwei.constants import EARTHLY_BRANCHES, HEAVENLY_STEMS, SIHUA_BY_STEM
from tianshu.ziwei.schema import PalaceName, SihuaType

ConditionFn = Callable[[Chart], bool]


# ==================================================================
# 命盘生成
# ==================================================================
# 60 甲子（年干支必须是合法组合）
_SIXTY_JIAZI: list[tuple[str, str]] = [
    (HEAVENLY_STEMS[i % 10], EARTHLY_BRANCHES[i % 12]) for i in range(60)
]


def generate_random_birth(rng: np.random.Generator) -> BirthSpec:
    """从 60 甲子 × 12 月 × 30 日 × 12 时 × 2 性别 中均匀采样。"""
    stem, branch = _SIXTY_JIAZI[int(rng.integers(0, 60))]
    month = int(rng.integers(1, 13))
    day = int(rng.integers(1, 31))
    hour = EARTHLY_BRANCHES[int(rng.integers(0, 12))]
    gender = "男" if rng.random() < 0.5 else "女"
    return BirthSpec(
        year_stem=stem,
        year_branch=branch,
        lunar_month=month,
        lunar_day=day,
        hour_branch=hour,
        gender=gender,
    )


# ==================================================================
# 规则定义
# ==================================================================
@dataclass
class LatentRule:
    """一条隐藏规则。"""
    description: str
    domain_name: PalaceName            # 写到哪个宫 head 的标签上
    label_idx: int                     # 写到第几个 label
    condition: ConditionFn             # 命盘条件
    p_pos: float = 0.85                # P(label=1 | condition=True)
    p_neg: float = 0.10                # P(label=1 | condition=False)


def _ming_has(star: str) -> ConditionFn:
    return lambda c: c.palace_by_name(PalaceName.MING).has_star(star)


def _palace_has(palace: PalaceName, star: str) -> ConditionFn:
    return lambda c: c.palace_by_name(palace).has_star(star)


def _palace_empty_main(palace: PalaceName) -> ConditionFn:
    return lambda c: len(c.palace_by_name(palace).main_stars) == 0


def _palace_has_sihua(palace: PalaceName, star: str, sihua: SihuaType) -> ConditionFn:
    def _fn(c: Chart) -> bool:
        for s in c.palace_by_name(palace).main_stars:
            if s.name == star and s.has_sihua(sihua):
                return True
        return False
    return _fn


def _any_sihua_in_palace(palace: PalaceName, sihua: SihuaType) -> ConditionFn:
    def _fn(c: Chart) -> bool:
        for s in c.palace_by_name(palace).main_stars:
            if s.has_sihua(sihua):
                return True
        return False
    return _fn


_SIHUA_ORDER = [SihuaType.LU, SihuaType.QUAN, SihuaType.KE, SihuaType.JI]


def _flies_sihua_from(
    from_palace: PalaceName,
    sihua: SihuaType,
    to_palace: PalaceName,
) -> ConditionFn:
    """from_palace 的天干化 sihua 的星是否落在 to_palace。

    这是飞宫四化核心语义，GAT 天然可以通过 FLY_* 边学到；
    FlatMLP 则需要同时编码【宫天干+四化对应关系+目标星位置】的三元条件。
    """
    sihua_idx = _SIHUA_ORDER.index(sihua)

    def _fn(c: Chart) -> bool:
        src = c.palace_by_name(from_palace)
        if src.stem not in SIHUA_BY_STEM:
            return False
        target_star = SIHUA_BY_STEM[src.stem][sihua_idx]
        return c.palace_by_name(to_palace).has_star(target_star)
    return _fn


def _opposite_palace_has(palace: PalaceName, star: str) -> ConditionFn:
    """对宫（地支 +6）含某星：测试 GAT 对对宫边的利用能力。"""
    opp_map = {
        PalaceName.MING: PalaceName.QIANYI,
        PalaceName.XIONGDI: PalaceName.JIAOYOU,
        PalaceName.FUQI: PalaceName.GUANLU,
        PalaceName.ZINV: PalaceName.TIANZHAI,
        PalaceName.CAIBO: PalaceName.FUDE,
        PalaceName.JIE: PalaceName.FUMU,
        PalaceName.QIANYI: PalaceName.MING,
        PalaceName.JIAOYOU: PalaceName.XIONGDI,
        PalaceName.GUANLU: PalaceName.FUQI,
        PalaceName.TIANZHAI: PalaceName.ZINV,
        PalaceName.FUDE: PalaceName.CAIBO,
        PalaceName.FUMU: PalaceName.JIE,
    }
    opp = opp_map[palace]
    return _palace_has(opp, star)


# 默认隐藏规则集（只用主星 + 生年四化，不依赖辅星）。
# 信号较强（p_pos=0.95, p_neg=0.03）便于快速验证架构能否学到规则。
DEFAULT_RULES: list[LatentRule] = [
    # —— 命宫 domain 0 ——
    LatentRule("命宫有紫微 → 领导气质",
               PalaceName.MING, 0, _ming_has("紫微"), 0.95, 0.03),
    LatentRule("命宫有天机+巨门 → 口才辩才",
               PalaceName.MING, 1,
               lambda c: _ming_has("天机")(c) and _ming_has("巨门")(c),
               0.95, 0.03),
    LatentRule("命宫主星生年化忌 → 自我压力大",
               PalaceName.MING, 2,
               _any_sihua_in_palace(PalaceName.MING, SihuaType.JI),
               0.95, 0.03),

    # —— 夫妻宫 domain 2 ——
    LatentRule("夫妻宫有太阳+太阴 → 感情波折",
               PalaceName.FUQI, 0,
               lambda c: _palace_has(PalaceName.FUQI, "太阳")(c) and _palace_has(PalaceName.FUQI, "太阴")(c),
               0.95, 0.03),
    LatentRule("夫妻宫有贪狼 → 桃花",
               PalaceName.FUQI, 1, _palace_has(PalaceName.FUQI, "贪狼"), 0.95, 0.03),
    LatentRule("夫妻宫主星生年化忌 → 婚姻刑伤",
               PalaceName.FUQI, 2,
               _any_sihua_in_palace(PalaceName.FUQI, SihuaType.JI),
               0.95, 0.03),

    # —— 财帛宫 domain 4 ——
    LatentRule("财帛宫有武曲 → 财务敏锐",
               PalaceName.CAIBO, 0, _palace_has(PalaceName.CAIBO, "武曲"), 0.95, 0.03),
    LatentRule("财帛宫生年化禄 → 财运旺",
               PalaceName.CAIBO, 1,
               _any_sihua_in_palace(PalaceName.CAIBO, SihuaType.LU),
               0.95, 0.03),

    # —— 官禄宫 domain 8 ——
    LatentRule("官禄宫主星空 → 事业漂泊",
               PalaceName.GUANLU, 0, _palace_empty_main(PalaceName.GUANLU), 0.95, 0.03),
    LatentRule("官禄宫有紫微或天府 → 领导事业",
               PalaceName.GUANLU, 1,
               lambda c: _palace_has(PalaceName.GUANLU, "紫微")(c) or _palace_has(PalaceName.GUANLU, "天府")(c),
               0.95, 0.03),

    # —— 福德宫 domain 10 ——
    LatentRule("福德宫有天同 → 享福闲适",
               PalaceName.FUDE, 0, _palace_has(PalaceName.FUDE, "天同"), 0.95, 0.03),
    LatentRule("福德宫主星生年化科 → 精神富足",
               PalaceName.FUDE, 1,
               _any_sihua_in_palace(PalaceName.FUDE, SihuaType.KE),
               0.95, 0.03),

    # ==================================================================
    # 跨宫规则（真正考验图结构先验的规则）
    # ==================================================================

    # —— 对宫冲 —— 夫妻宫 label 3：官禄宫(夫妻对宫)有破军 → 事业冲击感情
    LatentRule("官禄宫（夫妻对宫）有破军 → 事业冲击感情",
               PalaceName.FUQI, 3,
               _opposite_palace_has(PalaceName.FUQI, "破军"),
               0.95, 0.03),

    # —— 三合照 —— 财帛宫 label 2：子女宫(财帛三合之一)有紫微 → 财运加持
    LatentRule("子女宫（财帛三合）有紫微 → 财源庞大",
               PalaceName.CAIBO, 2,
               _palace_has(PalaceName.ZINV, "紫微"),
               0.95, 0.03),

    # —— 飞宫四化 —— 夫妻宫 label 4：命宫天干化忌飞入夫妻 → 感情困扰
    LatentRule("命宫天干化忌飞入夫妻宫 → 感情困扰",
               PalaceName.FUQI, 4,
               _flies_sihua_from(PalaceName.MING, SihuaType.JI, PalaceName.FUQI),
               0.95, 0.03),

    # —— 飞宫四化 —— 官禄宫 label 2：财帛天干化禄飞入官禄 → 事业财位
    LatentRule("财帛宫天干化禄飞入官禄宫 → 事业财位",
               PalaceName.GUANLU, 2,
               _flies_sihua_from(PalaceName.CAIBO, SihuaType.LU, PalaceName.GUANLU),
               0.95, 0.03),
]


# ==================================================================
# 生成
# ==================================================================
_PALACE_ORDER: list[PalaceName] = list(PalaceName)


def apply_rules(
    chart: Chart,
    rules: Sequence[LatentRule],
    rng: np.random.Generator,
    num_domains: int = 12,
    labels_per_domain: int = 8,
) -> np.ndarray:
    """把规则打到标签矩阵上，加入伯努利噪声。

    返回 (num_domains, labels_per_domain) 的 0/1 float32 矩阵。
    对规则未覆盖的 (d, l) 位置，保留一个非常稀疏的 base rate（默认 0.05）。
    """
    labels = np.zeros((num_domains, labels_per_domain), dtype=np.float32)
    # 未被规则覆盖的 cell 也给一个小 base rate，避免模型永远预测 0
    base_rate_untouched = 0.05
    covered = np.zeros_like(labels, dtype=bool)

    for rule in rules:
        d_idx = _PALACE_ORDER.index(rule.domain_name)
        l_idx = rule.label_idx
        covered[d_idx, l_idx] = True
        prob = rule.p_pos if rule.condition(chart) else rule.p_neg
        labels[d_idx, l_idx] = 1.0 if rng.random() < prob else 0.0

    # 未覆盖的 cell 打噪声
    mask_uncovered = ~covered
    noise = (rng.random(labels.shape) < base_rate_untouched).astype(np.float32)
    labels = np.where(mask_uncovered, noise, labels)
    return labels


def generate_dataset(
    n: int,
    rules: Sequence[LatentRule] = tuple(DEFAULT_RULES),
    seed: int = 42,
    num_domains: int = 12,
    labels_per_domain: int = 8,
    birth_year: int = 2000,
) -> tuple[list[Chart], np.ndarray, np.ndarray]:
    """生成 N 个命盘 + 标签矩阵 + 规则覆盖 mask。

    Returns:
        charts: list[Chart]
        labels: (N, num_domains, labels_per_domain) float32
        rule_mask: (num_domains, labels_per_domain) bool —— True 表示该 cell 由某条规则生成，
                   评估时应重点关注这些 cell（其他 cell 是 base rate 噪声）
    """
    rng = np.random.default_rng(seed)
    charts: list[Chart] = []
    labels_list: list[np.ndarray] = []
    for i in range(n):
        spec = generate_random_birth(rng)
        chart = compute_chart(spec, subject_id=f"syn-{i}", birth_year_gregorian=birth_year)
        charts.append(chart)
        labels_list.append(apply_rules(chart, rules, rng, num_domains, labels_per_domain))
    labels = np.stack(labels_list, axis=0)

    rule_mask = np.zeros((num_domains, labels_per_domain), dtype=bool)
    for r in rules:
        d_idx = _PALACE_ORDER.index(r.domain_name)
        rule_mask[d_idx, r.label_idx] = True
    return charts, labels, rule_mask
