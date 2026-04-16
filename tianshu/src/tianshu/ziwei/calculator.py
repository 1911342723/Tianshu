"""从生辰（干支/农历）直接生成紫微斗数命盘。

这是 Phase 1 基础设施之王——有了它，我们可以：
  - 批量生成任意数量的命盘（无需依赖文墨天机等第三方）
  - 做数据增强（同八字不同时辰对照组）
  - 独立跑实验

支持层次：
  ✅ 十二宫及天干定位
  ✅ 五行局
  ✅ 十四主星（紫微系 6 + 天府系 8）
  ✅ 生年四化
  ✅ 大限起止
  ⚠  辅星（禄存、擎羊、陀罗、火铃、左右、昌曲、魁钺、空劫、天马）—— 仅实现一部分
  ⬜ 神煞小星（咸池、华盖、天喜、红鸾等）—— Phase 2

验证策略：用颜.md、方.md 的真实盘作为回归基准，任何修改须通过 test。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tianshu.ziwei.constants import (
    EARTHLY_BRANCHES,
    HEAVENLY_STEMS,
    SIHUA_BY_STEM,
    TWELVE_PALACES,
)
from tianshu.ziwei.schema import (
    BirthInfo,
    Brightness,
    Chart,
    MajorPeriod,
    Palace,
    PalaceName,
    Sihua,
    SihuaSource,
    SihuaType,
    Star,
    StarKind,
)
from tianshu.ziwei.tables import (
    JU_NAME,
    TIANFU_SERIES_OFFSETS,
    WUHUDUN_YIN_STEM,
    ZIWEI_SERIES_OFFSETS,
    lookup_wuxing_ju_number,
    lookup_ziwei_branch_idx,
)


# ==================================================================
# 输入
# ==================================================================
@dataclass
class BirthSpec:
    """生辰输入（使用农历 + 干支）。

    month/day 是农历月日（数字）；hour_branch 是时辰地支。
    年干支和日干支需要调用方自行推得（可用 lunarcalendar 等库）。
    """
    year_stem: str          # 生年天干 甲乙...癸
    year_branch: str        # 生年地支 子丑...亥
    lunar_month: int        # 农历月 1-12（闰月按本月处理）
    lunar_day: int          # 农历日 1-30
    hour_branch: str        # 时辰地支
    day_stem: str | None = None     # 日干（可选，仅对盲派/八字需要）
    day_branch: str | None = None   # 日支（可选）
    gender: Literal["男", "女"] = "男"


# ==================================================================
# 基本定位
# ==================================================================
def _branch_idx(branch: str) -> int:
    return EARTHLY_BRANCHES.index(branch)


def _idx_to_branch(idx: int) -> str:
    return EARTHLY_BRANCHES[idx % 12]


def find_ming_palace(lunar_month: int, hour_branch: str) -> int:
    """命宫地支索引。

    公式：从寅宫顺数生月，再从该宫起子时逆数至生时。
    等价于：(1 + month - hour_idx) mod 12
    """
    h = _branch_idx(hour_branch)
    return (1 + lunar_month - h) % 12


def find_body_palace(lunar_month: int, hour_branch: str) -> int:
    """身宫地支索引。公式：(1 + month + hour_idx) mod 12"""
    h = _branch_idx(hour_branch)
    return (1 + lunar_month + h) % 12


def assign_palace_stems(year_stem: str) -> dict[str, str]:
    """确定十二宫各宫天干。返回 {地支: 天干}。

    基于五虎遁：生年天干决定寅宫天干，其后顺排。
    """
    yin_stem = WUHUDUN_YIN_STEM[year_stem]
    yin_stem_idx = HEAVENLY_STEMS.index(yin_stem)
    out: dict[str, str] = {}
    # 寅宫地支索引 = 2
    for i, branch in enumerate(EARTHLY_BRANCHES):
        # 从寅宫 (idx=2) 开始顺数到当前地支
        steps = (i - 2) % 12
        stem_idx = (yin_stem_idx + steps) % 10
        out[branch] = HEAVENLY_STEMS[stem_idx]
    return out


# ==================================================================
# 主星布局
# ==================================================================
def place_main_stars(ju: int, lunar_day: int) -> dict[int, list[str]]:
    """返回 {地支索引: [星名...]}。"""
    ziwei_idx = lookup_ziwei_branch_idx(ju, lunar_day)
    tianfu_idx = (4 - ziwei_idx) % 12

    stars_by_branch: dict[int, list[str]] = {i: [] for i in range(12)}
    for name, off in ZIWEI_SERIES_OFFSETS:
        stars_by_branch[(ziwei_idx + off) % 12].append(name)
    for name, off in TIANFU_SERIES_OFFSETS:
        stars_by_branch[(tianfu_idx + off) % 12].append(name)
    return stars_by_branch


# ==================================================================
# 十二宫命名（按命宫逆时针逐宫命名：命、兄、夫、子、财、疾、迁、交、官、田、福、父）
# ==================================================================
_PALACE_NAMES_ORDER: tuple[PalaceName, ...] = (
    PalaceName.MING, PalaceName.XIONGDI, PalaceName.FUQI, PalaceName.ZINV,
    PalaceName.CAIBO, PalaceName.JIE, PalaceName.QIANYI, PalaceName.JIAOYOU,
    PalaceName.GUANLU, PalaceName.TIANZHAI, PalaceName.FUDE, PalaceName.FUMU,
)


def assign_palace_names(ming_branch_idx: int) -> dict[int, PalaceName]:
    """从命宫逆时针（地支减 1 方向）给十二宫命名。"""
    out: dict[int, PalaceName] = {}
    for k, name in enumerate(_PALACE_NAMES_ORDER):
        out[(ming_branch_idx - k) % 12] = name
    return out


# ==================================================================
# 大限范围
# ==================================================================
def compute_major_periods(
    ju: int,
    gender: Literal["男", "女"],
    year_stem: str,
    ming_branch_idx: int,
    palace_names_by_branch: dict[int, PalaceName],
    palace_stems: dict[str, str],
    start_year: int,
) -> list[MajorPeriod]:
    """大限起止 + 方向。

    规则：起运年龄 = 五行局数。
    阳男阴女顺行（从命宫起顺数），阴男阳女逆行。
    """
    yang_stems = {"甲", "丙", "戊", "庚", "壬"}
    is_yang = year_stem in yang_stems
    forward = (is_yang and gender == "男") or (not is_yang and gender == "女")

    out: list[MajorPeriod] = []
    for i in range(12):
        step = i if forward else -i
        branch_idx = (ming_branch_idx + step) % 12
        branch = _idx_to_branch(branch_idx)
        stem = palace_stems[branch]
        start_age = ju + i * 10
        end_age = start_age + 9
        # 虚岁 x → 第 (x-1) 年对应公历
        # 命主出生年 = start_year - 1（虚岁1）→ 虚岁 n 年份 = start_year - 1 + n
        syear = start_year - 1 + start_age
        eyear = start_year - 1 + end_age
        sihua_stars = SIHUA_BY_STEM[stem]
        out.append(
            MajorPeriod(
                index=i + 1,
                palace_ganzhi=stem + branch,
                start_year=syear,
                end_year=eyear,
                start_age_xu=start_age,
                end_age_xu=end_age,
                sihua=[
                    (SihuaType.LU, sihua_stars[0]),
                    (SihuaType.QUAN, sihua_stars[1]),
                    (SihuaType.KE, sihua_stars[2]),
                    (SihuaType.JI, sihua_stars[3]),
                ],
            )
        )
    return out


# ==================================================================
# 主入口
# ==================================================================
def compute_chart(
    spec: BirthSpec,
    *,
    subject_id: str = "unnamed",
    birth_year_gregorian: int | None = None,
) -> Chart:
    """从生辰生成完整 Chart。"""
    # 1. 命宫 / 身宫
    ming_idx = find_ming_palace(spec.lunar_month, spec.hour_branch)
    body_idx = find_body_palace(spec.lunar_month, spec.hour_branch)

    # 2. 十二宫天干
    palace_stems = assign_palace_stems(spec.year_stem)

    # 3. 十二宫命名
    palace_names_by_branch = assign_palace_names(ming_idx)

    # 4. 五行局
    ming_branch = _idx_to_branch(ming_idx)
    ming_ganzhi = palace_stems[ming_branch] + ming_branch
    ju = lookup_wuxing_ju_number(ming_ganzhi)

    # 5. 主星布局
    stars_by_branch = place_main_stars(ju, spec.lunar_day)

    # 6. 生年四化
    lu, quan, ke, ji = SIHUA_BY_STEM[spec.year_stem]
    sihua_map: dict[str, SihuaType] = {lu: SihuaType.LU, quan: SihuaType.QUAN, ke: SihuaType.KE, ji: SihuaType.JI}

    # 7. 构建 Palace 对象
    palaces: dict[PalaceName, Palace] = {}
    for branch_idx in range(12):
        branch = _idx_to_branch(branch_idx)
        pname = palace_names_by_branch[branch_idx]
        stem = palace_stems[branch]
        stars: list[Star] = []
        for star_name in stars_by_branch[branch_idx]:
            sihua_list: list[Sihua] = []
            if star_name in sihua_map:
                sihua_list.append(
                    Sihua(type=sihua_map[star_name], source=SihuaSource.SHENG_NIAN)
                )
            stars.append(
                Star(
                    name=star_name,
                    kind=StarKind.MAIN,
                    brightness=None,  # 庙旺表尚未加入——Phase 2 补充
                    sihua=sihua_list,
                )
            )
        palaces[pname] = Palace(
            name=pname,
            stem=stem,
            branch=branch,
            is_body_palace=(branch_idx == body_idx),
            main_stars=stars,
        )

    # 8. 大限
    major_periods: list[MajorPeriod] = []
    if birth_year_gregorian is not None:
        major_periods = compute_major_periods(
            ju=ju,
            gender=spec.gender,
            year_stem=spec.year_stem,
            ming_branch_idx=ming_idx,
            palace_names_by_branch=palace_names_by_branch,
            palace_stems=palace_stems,
            start_year=birth_year_gregorian,
        )

    birth = BirthInfo(
        gender=spec.gender,
        wuxing_ju=JU_NAME[ju],
        body_palace_branch=_idx_to_branch(body_idx),
    )

    return Chart(
        subject_id=subject_id,
        birth=birth,
        palaces=palaces,
        major_periods=major_periods,
        year_stem=spec.year_stem,
        year_branch=spec.year_branch,
    )
