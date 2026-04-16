"""calculator.py 回归测试：用颜、方两个真实命盘做基准。

颜：癸未年农历四月三十日寅时男
方：壬午年农历六月十八日子时女
"""
from __future__ import annotations

import pytest

from tianshu.ziwei.calculator import (
    BirthSpec,
    assign_palace_names,
    assign_palace_stems,
    compute_chart,
    find_body_palace,
    find_ming_palace,
    place_main_stars,
)
from tianshu.ziwei.schema import PalaceName, SihuaType


# ==========================================================
# 颜：癸未年 农历四月三十日 寅时 男
# 预期命盘：命宫[乙卯] 天机、巨门；紫微在辰；天府在子；水二局；身宫未
# ==========================================================
YAN = BirthSpec(
    year_stem="癸",
    year_branch="未",
    lunar_month=4,
    lunar_day=30,
    hour_branch="寅",
    gender="男",
)


def test_yan_basic_positions():
    assert find_ming_palace(4, "寅") == 3  # 卯
    assert find_body_palace(4, "寅") == 7  # 未


def test_yan_palace_stems():
    stems = assign_palace_stems("癸")
    assert stems["寅"] == "甲"
    assert stems["卯"] == "乙"
    assert stems["辰"] == "丙"
    assert stems["巳"] == "丁"
    assert stems["亥"] == "癸"


def test_yan_main_stars():
    stars = place_main_stars(ju=2, lunar_day=30)
    assert "紫微" in stars[4]        # 辰
    assert "天相" in stars[4]
    assert "天机" in stars[3]        # 卯
    assert "巨门" in stars[3]
    assert "太阳" in stars[1]        # 丑
    assert "太阴" in stars[1]
    assert "武曲" in stars[0]        # 子
    assert "天府" in stars[0]
    assert "天同" in stars[11]       # 亥
    assert "廉贞" in stars[8]        # 申
    assert "贪狼" in stars[2]        # 寅
    assert "天梁" in stars[5]        # 巳
    assert "七杀" in stars[6]        # 午
    assert "破军" in stars[10]       # 戌


def test_yan_full_chart():
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)
    ming = chart.palace_by_name(PalaceName.MING)
    assert ming.ganzhi == "乙卯"
    assert {s.name for s in ming.main_stars} == {"天机", "巨门"}

    fuqi = chart.palace_by_name(PalaceName.FUQI)
    assert fuqi.ganzhi == "乙丑"
    assert {s.name for s in fuqi.main_stars} == {"太阳", "太阴"}

    guanlu = chart.palace_by_name(PalaceName.GUANLU)
    assert guanlu.ganzhi == "己未"
    assert guanlu.is_body_palace

    fude = chart.palace_by_name(PalaceName.FUDE)
    assert fude.ganzhi == "丁巳"
    assert {s.name for s in fude.main_stars} == {"天梁"}


def test_yan_sihua():
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)
    # 癸 → (破军禄, 巨门权, 太阴科, 贪狼忌)
    pomei = None
    for pal in chart.palaces.values():
        for s in pal.main_stars:
            if s.name == "破军":
                pomei = s
    assert pomei is not None
    assert pomei.has_sihua(SihuaType.LU)


def test_yan_major_periods():
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)
    assert len(chart.major_periods) == 12
    mp1 = chart.major_periods[0]
    assert mp1.palace_ganzhi == "乙卯"
    assert mp1.start_age_xu == 2   # 水二局 -> 2 虚岁起
    assert mp1.end_age_xu == 11
    assert mp1.start_year == 2004  # 虚岁2 = 2004
    mp2 = chart.major_periods[1]
    # 阴男逆行 -> 下一大限为兄弟宫（寅）
    assert mp2.palace_ganzhi == "甲寅"


# ==========================================================
# 方：壬午年 农历六月十八日 子时 女
# 预期命盘：命宫[丁未] 太阳、太阴；紫微在戌；天府在午；水二局；身宫未
# ==========================================================
FANG = BirthSpec(
    year_stem="壬",
    year_branch="午",
    lunar_month=6,
    lunar_day=18,
    hour_branch="子",
    gender="女",
)


def test_fang_basic_positions():
    assert find_ming_palace(6, "子") == 7   # 未
    assert find_body_palace(6, "子") == 7   # 未（同宫）


def test_fang_main_stars():
    stars = place_main_stars(ju=2, lunar_day=18)
    assert "紫微" in stars[10]       # 戌
    assert "天相" in stars[10]
    assert "天府" in stars[6]        # 午
    assert "武曲" in stars[6]
    assert "太阳" in stars[7]        # 未
    assert "太阴" in stars[7]
    assert "天机" in stars[9]        # 酉
    assert "巨门" in stars[9]
    assert "廉贞" in stars[2]        # 寅
    assert "天同" in stars[5]        # 巳
    assert "贪狼" in stars[8]        # 申
    assert "天梁" in stars[11]       # 亥
    assert "七杀" in stars[0]        # 子
    assert "破军" in stars[4]        # 辰


def test_fang_full_chart():
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)
    ming = chart.palace_by_name(PalaceName.MING)
    assert ming.ganzhi == "丁未"
    assert {s.name for s in ming.main_stars} == {"太阳", "太阴"}
    assert ming.is_body_palace

    tianzhai = chart.palace_by_name(PalaceName.TIANZHAI)
    assert tianzhai.ganzhi == "庚戌"
    assert {s.name for s in tianzhai.main_stars} == {"紫微", "天相"}

    xiongdi = chart.palace_by_name(PalaceName.XIONGDI)
    assert xiongdi.ganzhi == "丙午"
    assert {s.name for s in xiongdi.main_stars} == {"武曲", "天府"}


def test_fang_sihua():
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)
    # 壬 → (天梁禄, 紫微权, 左辅科, 武曲忌)
    guanlu = chart.palace_by_name(PalaceName.GUANLU)  # 辛亥
    tianliang = next(s for s in guanlu.main_stars if s.name == "天梁")
    assert tianliang.has_sihua(SihuaType.LU)

    tianzhai = chart.palace_by_name(PalaceName.TIANZHAI)
    ziwei = next(s for s in tianzhai.main_stars if s.name == "紫微")
    assert ziwei.has_sihua(SihuaType.QUAN)

    xiongdi = chart.palace_by_name(PalaceName.XIONGDI)
    wuqu = next(s for s in xiongdi.main_stars if s.name == "武曲")
    assert wuqu.has_sihua(SihuaType.JI)


def test_fang_major_periods():
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)
    assert len(chart.major_periods) == 12
    mp1 = chart.major_periods[0]
    assert mp1.palace_ganzhi == "丁未"
    assert mp1.start_age_xu == 2

    # 阳女逆行 -> 第二大限为兄弟宫（午）
    mp2 = chart.major_periods[1]
    assert mp2.palace_ganzhi == "丙午"
    assert mp2.start_age_xu == 12
