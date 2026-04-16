"""紫微斗数命盘的结构化数据模型。

所有后续分析（断言验证、向量编码、神经网络输入）都基于这里的 pydantic 模型。
任何数据源（文墨天机 md、第三方 API、自研计算器）都必须最终映射到这些类型。
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, ConfigDict


# ==================================================================
# 枚举
# ==================================================================
class PalaceName(str, Enum):
    """十二宫（固定顺序）。"""
    MING = "命宫"
    XIONGDI = "兄弟宫"
    FUQI = "夫妻宫"
    ZINV = "子女宫"
    CAIBO = "财帛宫"
    JIE = "疾厄宫"
    QIANYI = "迁移宫"
    JIAOYOU = "交友宫"
    GUANLU = "官禄宫"
    TIANZHAI = "田宅宫"
    FUDE = "福德宫"
    FUMU = "父母宫"


class StarKind(str, Enum):
    """星曜类别。"""
    MAIN = "main"        # 十四主星
    AUX_LUCKY = "aux_l"  # 六吉
    AUX_HARM = "aux_h"   # 六煞
    LU_MA = "lu_ma"      # 禄存、天马
    MINOR = "minor"      # 小星
    SHEN_SHA = "shensha" # 神煞


class Brightness(str, Enum):
    MIAO = "庙"
    WANG = "旺"
    DE = "得"
    LI = "利"
    PING = "平"
    BU = "不"
    XIAN = "陷"


class SihuaType(str, Enum):
    LU = "禄"
    QUAN = "权"
    KE = "科"
    JI = "忌"


class SihuaSource(str, Enum):
    """四化来源——钦天/飞星派极重视的分类。"""
    SHENG_NIAN = "生年"       # 生年四化
    LI_XIN = "离心自化"        # 本宫自化（↓）
    XIANG_XIN = "向心自化"     # 从对宫化入（↑）
    DA_XIAN = "大限"
    LIU_NIAN = "流年"


# ==================================================================
# 原子单元：一颗星
# ==================================================================
class Sihua(BaseModel):
    """一次四化事件。"""
    type: SihuaType
    source: SihuaSource

    def __str__(self) -> str:
        return f"[{self.source.value}{self.type.value}]"


class Star(BaseModel):
    """一颗星，含庙旺与四化信息。"""
    name: str
    kind: StarKind
    brightness: Optional[Brightness] = None
    sihua: list[Sihua] = Field(default_factory=list)

    model_config = ConfigDict(frozen=False)

    def has_sihua(self, type_: SihuaType) -> bool:
        return any(s.type == type_ for s in self.sihua)

    def brightness_score(self) -> float:
        """-> [0, 1]。没有庙旺信息时返回 0.5。"""
        if self.brightness is None:
            return 0.5
        from tianshu.ziwei.constants import BRIGHTNESS_SCORE
        return BRIGHTNESS_SCORE[self.brightness.value]


# ==================================================================
# 宫位
# ==================================================================
class Palace(BaseModel):
    """一个宫位。"""
    name: PalaceName
    stem: str                      # 宫位天干，如 "甲"
    branch: str                    # 宫位地支，如 "子"
    is_body_palace: bool = False   # 身宫
    is_laiyin_palace: bool = False # 来因宫

    main_stars: list[Star] = Field(default_factory=list)
    aux_stars: list[Star] = Field(default_factory=list)
    minor_stars: list[Star] = Field(default_factory=list)
    shensha: list[str] = Field(default_factory=list)   # 神煞

    major_period_range: Optional[tuple[int, int]] = None  # 大限虚岁范围

    @property
    def ganzhi(self) -> str:
        return f"{self.stem}{self.branch}"

    @property
    def all_stars(self) -> list[Star]:
        return [*self.main_stars, *self.aux_stars, *self.minor_stars]

    def has_star(self, name: str) -> bool:
        return any(s.name == name for s in self.all_stars)

    def find_star(self, name: str) -> Optional[Star]:
        for s in self.all_stars:
            if s.name == name:
                return s
        return None


# ==================================================================
# 大限 & 流年
# ==================================================================
class Flow(BaseModel):
    """一个流年。"""
    year: int                      # 公历年份
    age_xu: int                    # 虚岁
    year_ganzhi: str               # 流年干支，如 "甲申"
    palace_ganzhi: str             # 该年流年命宫干支
    sihua: list[tuple[SihuaType, str]] = Field(default_factory=list)
    # sihua: 例如 [("禄","廉贞"), ("权","破军"), ("科","武曲"), ("忌","太阳")]


class MajorPeriod(BaseModel):
    """一个大限（10 年）。"""
    index: int                     # 第几大限（1-12）
    palace_ganzhi: str             # 大限命宫干支
    start_year: int
    end_year: int
    start_age_xu: int
    end_age_xu: int
    sihua: list[tuple[SihuaType, str]] = Field(default_factory=list)
    flows: list[Flow] = Field(default_factory=list)


# ==================================================================
# 基本信息
# ==================================================================
class BirthInfo(BaseModel):
    gender: Literal["男", "女"]
    solar_time: Optional[str] = None      # 钟表时间
    true_solar_time: Optional[str] = None # 真太阳时
    lunar_time: Optional[str] = None      # 农历
    four_pillars: Optional[str] = None    # 节气四柱
    wuxing_ju: Optional[str] = None       # 五行局
    body_master: Optional[str] = None     # 身主
    life_master: Optional[str] = None     # 命主
    body_palace_branch: Optional[str] = None


# ==================================================================
# 命盘（顶层）
# ==================================================================
class Chart(BaseModel):
    """一个完整的紫微斗数命盘。"""
    subject_id: str                # 命主标识（匿名 ID）
    birth: BirthInfo
    palaces: dict[PalaceName, Palace]
    major_periods: list[MajorPeriod] = Field(default_factory=list)

    # 方便直接访问生年干支
    year_stem: Optional[str] = None
    year_branch: Optional[str] = None

    def palace_by_name(self, name: PalaceName | str) -> Palace:
        if isinstance(name, str):
            name = PalaceName(name)
        return self.palaces[name]

    def palace_by_branch(self, branch: str) -> Optional[Palace]:
        for p in self.palaces.values():
            if p.branch == branch:
                return p
        return None

    def summary(self) -> str:
        lines = [
            f"Subject: {self.subject_id}",
            f"Gender: {self.birth.gender}",
            f"Five-Element Rank: {self.birth.wuxing_ju}",
            f"Body Palace: {self.birth.body_palace_branch}",
            "",
            "Palaces:",
        ]
        for name, pal in self.palaces.items():
            main = ", ".join(s.name for s in pal.main_stars) or "-"
            lines.append(
                f"  {name.value}[{pal.ganzhi}]"
                f"{' [身]' if pal.is_body_palace else ''}"
                f"{' [来因]' if pal.is_laiyin_palace else ''}"
                f": {main}"
            )
        return "\n".join(lines)
