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


# ==========================================================
# 辅星回归测试（对照 yan.md / fang.md 真实盘）
# ==========================================================
def test_yan_aux_stars():
    """颜盘辅星验证（对照文墨天机输出）。"""
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)

    # 子女宫[甲子]: 禄存, 铃星
    zinv = chart.palace_by_name(PalaceName.ZINV)
    assert zinv.has_star("禄存"), f"子女宫缺禄存, 有: {[s.name for s in zinv.aux_stars]}"
    assert zinv.has_star("铃星"), f"子女宫缺铃星, 有: {[s.name for s in zinv.aux_stars]}"

    # 夫妻宫[乙丑]: 擎羊, 地劫
    fuqi = chart.palace_by_name(PalaceName.FUQI)
    assert fuqi.has_star("擎羊")
    assert fuqi.has_star("地劫")

    # 命宫[乙卯]: 天魁
    ming = chart.palace_by_name(PalaceName.MING)
    assert ming.has_star("天魁")

    # 福德宫[丁巳]: 天钺, 天马
    fude = chart.palace_by_name(PalaceName.FUDE)
    assert fude.has_star("天钺")
    assert fude.has_star("天马")

    # 田宅宫[戊午]: 文曲
    tianzhai = chart.palace_by_name(PalaceName.TIANZHAI)
    assert tianzhai.has_star("文曲")

    # 官禄宫[己未]: 左辅, 右弼
    guanlu = chart.palace_by_name(PalaceName.GUANLU)
    assert guanlu.has_star("左辅")
    assert guanlu.has_star("右弼")

    # 交友宫[庚申]: 文昌
    jiaoyou = chart.palace_by_name(PalaceName.JIAOYOU)
    assert jiaoyou.has_star("文昌")

    # 迁移宫[辛酉]: 地空
    qianyi = chart.palace_by_name(PalaceName.QIANYI)
    assert qianyi.has_star("地空")

    # 财帛宫[癸亥]: 陀罗, 火星
    caibo = chart.palace_by_name(PalaceName.CAIBO)
    assert caibo.has_star("陀罗")
    assert caibo.has_star("火星")


def test_fang_aux_stars():
    """方盘辅星验证（对照文墨天机输出）。"""
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)

    # 交友宫[壬子]: 擎羊
    jiaoyou = chart.palace_by_name(PalaceName.JIAOYOU)
    assert jiaoyou.has_star("擎羊")

    # 迁移宫[癸丑]: 火星
    qianyi = chart.palace_by_name(PalaceName.QIANYI)
    assert qianyi.has_star("火星")

    # 财帛宫[癸卯]: 天魁, 铃星
    caibo = chart.palace_by_name(PalaceName.CAIBO)
    assert caibo.has_star("天魁")
    assert caibo.has_star("铃星")

    # 子女宫[甲辰]: 文曲
    zinv = chart.palace_by_name(PalaceName.ZINV)
    assert zinv.has_star("文曲")

    # 夫妻宫[乙巳]: 右弼, 天钺
    fuqi = chart.palace_by_name(PalaceName.FUQI)
    assert fuqi.has_star("右弼")
    assert fuqi.has_star("天钺")

    # 父母宫[戊申]: 天马
    fumu = chart.palace_by_name(PalaceName.FUMU)
    assert fumu.has_star("天马")

    # 福德宫[己酉]: 左辅（生年科）
    fude = chart.palace_by_name(PalaceName.FUDE)
    assert fude.has_star("左辅")
    zuofu = fude.find_star("左辅")
    assert zuofu is not None
    assert zuofu.has_sihua(SihuaType.KE), "左辅应有生年科（壬→左辅科）"

    # 田宅宫[庚戌]: 文昌, 陀罗
    tianzhai = chart.palace_by_name(PalaceName.TIANZHAI)
    assert tianzhai.has_star("文昌")
    assert tianzhai.has_star("陀罗")

    # 官禄宫[辛亥]: 禄存, 地劫, 地空
    guanlu = chart.palace_by_name(PalaceName.GUANLU)
    assert guanlu.has_star("禄存")
    assert guanlu.has_star("地劫")
    assert guanlu.has_star("地空")


# ==========================================================
# 庙旺回归测试（对照 yan.md / fang.md 真实盘）
# ==========================================================
from tianshu.ziwei.schema import Brightness


def test_yan_brightness():
    """颜盘主星庙旺验证。"""
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)

    # 命宫[卯]: 天机旺, 巨门庙
    ming = chart.palace_by_name(PalaceName.MING)
    tianji = ming.find_star("天机")
    assert tianji is not None and tianji.brightness == Brightness.WANG
    jumen = ming.find_star("巨门")
    assert jumen is not None and jumen.brightness == Brightness.MIAO

    # 夫妻宫[丑]: 太阳不, 太阴庙
    fuqi = chart.palace_by_name(PalaceName.FUQI)
    taiyang = fuqi.find_star("太阳")
    assert taiyang is not None and taiyang.brightness == Brightness.BU
    taiyin = fuqi.find_star("太阴")
    assert taiyin is not None and taiyin.brightness == Brightness.MIAO

    # 父母宫[辰]: 紫微得, 天相得
    fumu = chart.palace_by_name(PalaceName.FUMU)
    ziwei = fumu.find_star("紫微")
    assert ziwei is not None and ziwei.brightness == Brightness.DE
    tianxiang = fumu.find_star("天相")
    assert tianxiang is not None and tianxiang.brightness == Brightness.DE

    # 疾厄宫[戌]: 破军旺
    jie = chart.palace_by_name(PalaceName.JIE)
    pojun = jie.find_star("破军")
    assert pojun is not None and pojun.brightness == Brightness.WANG


def test_fang_brightness():
    """方盘主星+辅星庙旺验证。"""
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)

    # 命宫[未]: 太阳得, 太阴不
    ming = chart.palace_by_name(PalaceName.MING)
    taiyang = ming.find_star("太阳")
    assert taiyang is not None and taiyang.brightness == Brightness.DE
    taiyin = ming.find_star("太阴")
    assert taiyin is not None and taiyin.brightness == Brightness.BU

    # 兄弟宫[午]: 武曲旺, 天府旺
    xiongdi = chart.palace_by_name(PalaceName.XIONGDI)
    wuqu = xiongdi.find_star("武曲")
    assert wuqu is not None and wuqu.brightness == Brightness.WANG
    tianfu = xiongdi.find_star("天府")
    assert tianfu is not None and tianfu.brightness == Brightness.WANG

    # 官禄宫[亥]: 天梁陷
    guanlu = chart.palace_by_name(PalaceName.GUANLU)
    tianliang = guanlu.find_star("天梁")
    assert tianliang is not None and tianliang.brightness == Brightness.XIAN

    # 辅星: 田宅宫[戌] 文昌陷, 陀罗庙
    tianzhai = chart.palace_by_name(PalaceName.TIANZHAI)
    wenchang = tianzhai.find_star("文昌")
    assert wenchang is not None and wenchang.brightness == Brightness.XIAN
    tuoluo = tianzhai.find_star("陀罗")
    assert tuoluo is not None and tuoluo.brightness == Brightness.MIAO

    # 辅星: 福德宫[酉] 左辅陷
    fude = chart.palace_by_name(PalaceName.FUDE)
    zuofu = fude.find_star("左辅")
    assert zuofu is not None and zuofu.brightness == Brightness.XIAN


# ==========================================================
# 来因宫回归测试
# ==========================================================
def test_yan_laiyin():
    """颜：来因宫 = 财帛宫[癸亥]（宫干癸 = 年干癸）。"""
    chart = compute_chart(YAN, subject_id="yan", birth_year_gregorian=2003)
    caibo = chart.palace_by_name(PalaceName.CAIBO)
    assert caibo.ganzhi == "癸亥"
    assert caibo.is_laiyin_palace
    # 其他宫不应是来因宫
    for pname, pal in chart.palaces.items():
        if pname != PalaceName.CAIBO:
            assert not pal.is_laiyin_palace, f"{pname.value} 不应是来因宫"


def test_fang_laiyin():
    """方：来因宫 = 疾厄宫[壬寅]（宫干壬 = 年干壬）。"""
    chart = compute_chart(FANG, subject_id="fang", birth_year_gregorian=2002)
    jie = chart.palace_by_name(PalaceName.JIE)
    assert jie.ganzhi == "壬寅"
    assert jie.is_laiyin_palace
    for pname, pal in chart.palaces.items():
        if pname != PalaceName.JIE:
            assert not pal.is_laiyin_palace, f"{pname.value} 不应是来因宫"
