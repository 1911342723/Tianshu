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
