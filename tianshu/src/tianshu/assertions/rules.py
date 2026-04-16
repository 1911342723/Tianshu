"""初始断言库——从经典文献里挑选最具代表性、可量化的断言先入库。

当前只录入了 Phase 0 演示用的一小批（10 条），后续会扩展到数百条。
每条断言都可独立运行于统计检验。
"""
from __future__ import annotations

from tianshu.assertions.dsl import (
    Assertion, Domain, Polarity, register,
)
from tianshu.ziwei.schema import Chart, PalaceName, SihuaType


# ------------------------------------------------------------------
# Helper predicates
# ------------------------------------------------------------------
def _palace_has_star_with_sihua(chart: Chart, palace: PalaceName, star: str, stype: SihuaType) -> bool:
    p = chart.palaces.get(palace)
    if not p:
        return False
    s = p.find_star(star)
    return s is not None and s.has_sihua(stype)


def _palace_has_any(chart: Chart, palace: PalaceName, stars: list[str]) -> bool:
    p = chart.palaces.get(palace)
    if not p:
        return False
    return any(p.has_star(s) for s in stars)


def _palace_has_all(chart: Chart, palace: PalaceName, stars: list[str]) -> bool:
    p = chart.palaces.get(palace)
    if not p:
        return False
    return all(p.has_star(s) for s in stars)


# ------------------------------------------------------------------
# 命宫系（personality, speech）
# ------------------------------------------------------------------
register(Assertion(
    id="ziwei.ming.jumen.quan",
    description="命宫巨门化权 → 口才出众、善辩",
    school="综合",
    condition=lambda c: _palace_has_star_with_sihua(
        c, PalaceName.MING, "巨门", SihuaType.QUAN
    ),
    domain=Domain.SPEECH,
    polarity=Polarity.POSITIVE,
    reference="紫微斗数全书 / 文曲巨门章",
))

register(Assertion(
    id="ziwei.ming.jumen.ji",
    description="命宫巨门化忌 → 口舌是非、误解多",
    school="综合",
    condition=lambda c: _palace_has_star_with_sihua(
        c, PalaceName.MING, "巨门", SihuaType.JI
    ),
    domain=Domain.SPEECH,
    polarity=Polarity.NEGATIVE,
    reference="紫微斗数全书",
))

register(Assertion(
    id="ziwei.ming.tianji_jumen",
    description="命宫天机巨门（机巨卯酉格）→ 聪明好辩、多思虑",
    school="三合",
    condition=lambda c: _palace_has_all(c, PalaceName.MING, ["天机", "巨门"]),
    domain=Domain.PERSONALITY,
    polarity=Polarity.NEUTRAL,
    reference="三合派经典格局",
))

# ------------------------------------------------------------------
# 夫妻宫系（marriage, love_style）
# ------------------------------------------------------------------
register(Assertion(
    id="ziwei.fuqi.tianyi_rumiao",
    description="夫妻宫天同入庙 → 配偶温和、婚姻稳定",
    school="三合",
    condition=lambda c: (
        (p := c.palaces.get(PalaceName.FUQI)) is not None
        and (s := p.find_star("天同")) is not None
        and s.brightness is not None and s.brightness.value == "庙"
    ),
    domain=Domain.MARRIAGE,
    polarity=Polarity.POSITIVE,
    reference="三合派",
))

register(Assertion(
    id="ziwei.fuqi.qingyang_dijie",
    description="夫妻宫擎羊+地劫 → 感情刑伤、波折多",
    school="综合",
    condition=lambda c: _palace_has_all(c, PalaceName.FUQI, ["擎羊", "地劫"]),
    domain=Domain.MARRIAGE,
    polarity=Polarity.NEGATIVE,
    reference="紫微煞曜论",
))

register(Assertion(
    id="ziwei.fuqi.taiyin.zihua_ji",
    description="夫妻宫太阴自化忌 → 感情持有力弱、易得易失",
    school="飞星",
    condition=lambda c: (
        (p := c.palaces.get(PalaceName.FUQI)) is not None
        and (s := p.find_star("太阴")) is not None
        and any(sh.type == SihuaType.JI and sh.source.value == "离心自化" for sh in s.sihua)
    ),
    domain=Domain.MARRIAGE,
    polarity=Polarity.NEGATIVE,
    reference="飞星派四化论",
))

# ------------------------------------------------------------------
# 官禄宫系（career）
# ------------------------------------------------------------------
register(Assertion(
    id="ziwei.guanlu.zuofu_youbi",
    description="官禄宫左辅右弼 → 下属众多、事业有助力",
    school="综合",
    condition=lambda c: _palace_has_all(c, PalaceName.GUANLU, ["左辅", "右弼"]),
    domain=Domain.CAREER,
    polarity=Polarity.POSITIVE,
    reference="三合派辅弼论",
))

register(Assertion(
    id="ziwei.guanlu.tianliang_lu",
    description="官禄宫天梁化禄 → 事业自带福荫、长辈提携",
    school="综合",
    condition=lambda c: _palace_has_star_with_sihua(
        c, PalaceName.GUANLU, "天梁", SihuaType.LU
    ),
    domain=Domain.CAREER,
    polarity=Polarity.POSITIVE,
    reference="综合派化禄论",
))

# ------------------------------------------------------------------
# 财帛/田宅系
# ------------------------------------------------------------------
register(Assertion(
    id="ziwei.tianzhai.ziwei_quan",
    description="田宅宫紫微化权 → 家世/置产层级较高",
    school="综合",
    condition=lambda c: _palace_has_star_with_sihua(
        c, PalaceName.TIANZHAI, "紫微", SihuaType.QUAN
    ),
    domain=Domain.HOUSING,
    polarity=Polarity.POSITIVE,
    reference="综合派",
))

# ------------------------------------------------------------------
# 兄弟/交友系
# ------------------------------------------------------------------
register(Assertion(
    id="ziwei.xiongdi.wuqu_ji",
    description="兄弟宫武曲化忌 → 与兄弟/合伙人财务纠葛",
    school="飞星",
    condition=lambda c: _palace_has_star_with_sihua(
        c, PalaceName.XIONGDI, "武曲", SihuaType.JI
    ),
    domain=Domain.SOCIAL,
    polarity=Polarity.NEGATIVE,
    reference="飞星派宫干四化",
))


# ------------------------------------------------------------------
# 辅星相关规则（六吉六煞经典论断）
# ------------------------------------------------------------------

# ---- 六吉 ----
register(Assertion(
    id="ziwei.ming.zuofu_youbi",
    description="命宫左辅右弼同宫 → 人缘极佳、贵人多助",
    school="综合",
    condition=lambda c: _palace_has_all(c, PalaceName.MING, ["左辅", "右弼"]),
    domain=Domain.PERSONALITY,
    polarity=Polarity.POSITIVE,
    reference="三合派辅弼论",
))

register(Assertion(
    id="ziwei.ming.wenchang_wenqu",
    description="命宫文昌文曲同宫 → 聪明好学、文采出众",
    school="综合",
    condition=lambda c: _palace_has_all(c, PalaceName.MING, ["文昌", "文曲"]),
    domain=Domain.EDUCATION,
    polarity=Polarity.POSITIVE,
    reference="三合派昌曲论",
))

register(Assertion(
    id="ziwei.ming.tiankui_tianyue",
    description="命宫天魁天钺同宫 → 逢凶化吉、贵人运强",
    school="综合",
    condition=lambda c: _palace_has_all(c, PalaceName.MING, ["天魁", "天钺"]),
    domain=Domain.PERSONALITY,
    polarity=Polarity.POSITIVE,
    reference="三合派魁钺论",
))

register(Assertion(
    id="ziwei.caibo.lucun",
    description="财帛宫有禄存 → 正财稳定、善于积蓄",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.CAIBO, ["禄存"]),
    domain=Domain.WEALTH,
    polarity=Polarity.POSITIVE,
    reference="综合派禄存论",
))

register(Assertion(
    id="ziwei.guanlu.wenchang",
    description="官禄宫有文昌 → 考试运佳、文职有利",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.GUANLU, ["文昌"]),
    domain=Domain.CAREER,
    polarity=Polarity.POSITIVE,
    reference="三合派昌曲论",
))

# ---- 六煞 ----
register(Assertion(
    id="ziwei.ming.qingyang",
    description="命宫有擎羊 → 性格刚烈、易有刑伤",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.MING, ["擎羊"]),
    domain=Domain.PERSONALITY,
    polarity=Polarity.NEGATIVE,
    reference="紫微煞曜论",
))

register(Assertion(
    id="ziwei.ming.tuoluo",
    description="命宫有陀罗 → 做事拖延、暗中消耗",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.MING, ["陀罗"]),
    domain=Domain.PERSONALITY,
    polarity=Polarity.NEGATIVE,
    reference="紫微煞曜论",
))

register(Assertion(
    id="ziwei.ming.huoxing_lingxing",
    description="命宫火星或铃星 → 性急冲动、意外风险",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.MING, ["火星", "铃星"]),
    domain=Domain.ACCIDENT,
    polarity=Polarity.NEGATIVE,
    reference="紫微煞曜论",
))

register(Assertion(
    id="ziwei.jie.qingyang_tuoluo",
    description="疾厄宫擎羊或陀罗 → 身体易有刑伤或慢性病",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.JIE, ["擎羊", "陀罗"]),
    domain=Domain.HEALTH,
    polarity=Polarity.NEGATIVE,
    reference="紫微煞曜论",
))

register(Assertion(
    id="ziwei.caibo.dikong_dijie",
    description="财帛宫地空或地劫 → 财来财去、不聚财",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.CAIBO, ["地空", "地劫"]),
    domain=Domain.WEALTH,
    polarity=Polarity.NEGATIVE,
    reference="综合派空劫论",
))

# ---- 禄马交驰 ----
register(Assertion(
    id="ziwei.lucun_tianma_same",
    description="禄存天马同宫 → 禄马交驰、财运亨通",
    school="综合",
    condition=lambda c: any(
        p.has_star("禄存") and p.has_star("天马")
        for p in c.palaces.values()
    ),
    domain=Domain.WEALTH,
    polarity=Polarity.POSITIVE,
    reference="三合派禄马论",
))

# ---- 铃昌陀武格 ----
register(Assertion(
    id="ziwei.lingchang_tuowu",
    description="铃星+文昌+陀罗+武曲同宫 → 铃昌陀武格，限运逢之不利",
    school="三合",
    condition=lambda c: any(
        p.has_star("铃星") and p.has_star("文昌") and p.has_star("陀罗") and p.has_star("武曲")
        for p in c.palaces.values()
    ),
    domain=Domain.ACCIDENT,
    polarity=Polarity.NEGATIVE,
    reference="三合派经典格局",
))

# ---- 火贪格 / 铃贪格 ----
register(Assertion(
    id="ziwei.huotan",
    description="火星+贪狼同宫 → 火贪格，暴发运",
    school="三合",
    condition=lambda c: any(
        p.has_star("火星") and p.has_star("贪狼")
        for p in c.palaces.values()
    ),
    domain=Domain.WEALTH,
    polarity=Polarity.POSITIVE,
    reference="三合派经典格局",
))

register(Assertion(
    id="ziwei.lingtan",
    description="铃星+贪狼同宫 → 铃贪格，暴发运",
    school="三合",
    condition=lambda c: any(
        p.has_star("铃星") and p.has_star("贪狼")
        for p in c.palaces.values()
    ),
    domain=Domain.WEALTH,
    polarity=Polarity.POSITIVE,
    reference="三合派经典格局",
))

# ---- 昌曲夹命 ----
register(Assertion(
    id="ziwei.changqu_jiaming",
    description="文昌文曲夹命宫 → 聪明绝顶、文采斐然",
    school="三合",
    condition=lambda c: _changqu_jia_ming(c),
    domain=Domain.EDUCATION,
    polarity=Polarity.POSITIVE,
    reference="三合派夹宫论",
))


def _changqu_jia_ming(chart: Chart) -> bool:
    """文昌文曲分别在命宫两邻宫。"""
    from tianshu.ziwei.constants import EARTHLY_BRANCHES
    ming = chart.palaces.get(PalaceName.MING)
    if not ming:
        return False
    bi = {b: i for i, b in enumerate(EARTHLY_BRANCHES)}
    idx = bi[ming.branch]
    left_branch = EARTHLY_BRANCHES[(idx - 1) % 12]
    right_branch = EARTHLY_BRANCHES[(idx + 1) % 12]
    left_p = chart.palace_by_branch(left_branch)
    right_p = chart.palace_by_branch(right_branch)
    if not left_p or not right_p:
        return False
    return (
        (left_p.has_star("文昌") and right_p.has_star("文曲"))
        or (left_p.has_star("文曲") and right_p.has_star("文昌"))
    )


# ---- 辅弼夹命 ----
register(Assertion(
    id="ziwei.fubi_jiaming",
    description="左辅右弼夹命宫 → 贵人环绕、事业有成",
    school="三合",
    condition=lambda c: _fubi_jia_ming(c),
    domain=Domain.CAREER,
    polarity=Polarity.POSITIVE,
    reference="三合派夹宫论",
))


def _fubi_jia_ming(chart: Chart) -> bool:
    """左辅右弼分别在命宫两邻宫。"""
    from tianshu.ziwei.constants import EARTHLY_BRANCHES
    ming = chart.palaces.get(PalaceName.MING)
    if not ming:
        return False
    bi = {b: i for i, b in enumerate(EARTHLY_BRANCHES)}
    idx = bi[ming.branch]
    left_branch = EARTHLY_BRANCHES[(idx - 1) % 12]
    right_branch = EARTHLY_BRANCHES[(idx + 1) % 12]
    left_p = chart.palace_by_branch(left_branch)
    right_p = chart.palace_by_branch(right_branch)
    if not left_p or not right_p:
        return False
    return (
        (left_p.has_star("左辅") and right_p.has_star("右弼"))
        or (left_p.has_star("右弼") and right_p.has_star("左辅"))
    )


# ---- 迁移宫辅星 ----
register(Assertion(
    id="ziwei.qianyi.dikong_dijie",
    description="迁移宫地空或地劫 → 出外不利、漂泊感",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.QIANYI, ["地空", "地劫"]),
    domain=Domain.MIGRATION,
    polarity=Polarity.NEGATIVE,
    reference="综合派空劫论",
))

register(Assertion(
    id="ziwei.qianyi.tianma",
    description="迁移宫有天马 → 出外运佳、适合远行发展",
    school="综合",
    condition=lambda c: _palace_has_any(c, PalaceName.QIANYI, ["天马"]),
    domain=Domain.MIGRATION,
    polarity=Polarity.POSITIVE,
    reference="综合派天马论",
))
