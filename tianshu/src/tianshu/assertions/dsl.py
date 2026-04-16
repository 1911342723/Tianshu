"""断言 DSL：定义可查询谓词、生活事件领域、断言注册表。

设计哲学：
  每条命理断言 = (条件函数 chart->bool, 预测领域 domain, 预测极性 polarity)
  这样我们能对任意命盘、任意真实事件数据做 2x2 列联表的统计。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from tianshu.ziwei.schema import Chart


# 我们关心的生活事件领域——就是紫微十二宫的现代翻译
class Domain(str, Enum):
    HEALTH = "health"                 # 疾厄
    WEALTH = "wealth"                 # 财帛
    CAREER = "career"                 # 官禄
    EDUCATION = "education"           # 父母/官禄
    FAMILY = "family"                 # 父母/兄弟
    MARRIAGE = "marriage"             # 夫妻
    LOVE_STYLE = "love_style"         # 夫妻（性质）
    OFFSPRING = "offspring"           # 子女
    HOUSING = "housing"               # 田宅
    SOCIAL = "social"                 # 交友
    MIGRATION = "migration"           # 迁移
    SPIRITUAL = "spiritual"           # 福德
    PERSONALITY = "personality"       # 命宫
    SPEECH = "speech"                 # 言语
    ACCIDENT = "accident"             # 血光意外


class Polarity(str, Enum):
    POSITIVE = "+"
    NEGATIVE = "-"
    NEUTRAL = "0"


ConditionFn = Callable[[Chart], bool]


@dataclass(frozen=True)
class Assertion:
    """一条可测的命理断言。"""
    id: str                   # e.g. "ziwei.ming.jumen.ji"
    description: str          # 人类可读描述
    school: str               # 流派：'三合' | '飞星' | '钦天' | '盲派' | '综合'
    condition: ConditionFn    # Chart -> bool  该命盘是否命中条件
    domain: Domain            # 预测哪个领域
    polarity: Polarity        # 正向 / 负向 / 中性
    reference: str = ""       # 古籍/现代出处


# 全局注册表
_REGISTRY: list[Assertion] = []


def register(a: Assertion) -> Assertion:
    """注册一条断言。"""
    if any(x.id == a.id for x in _REGISTRY):
        raise ValueError(f"duplicate assertion id: {a.id}")
    _REGISTRY.append(a)
    return a


def all_assertions() -> list[Assertion]:
    return list(_REGISTRY)


@dataclass
class AssertionHit:
    assertion_id: str
    triggered: bool
    domain: Domain
    polarity: Polarity


def evaluate_all(chart: Chart) -> list[AssertionHit]:
    """对一个命盘评估所有已注册断言。"""
    out: list[AssertionHit] = []
    for a in _REGISTRY:
        try:
            tr = bool(a.condition(chart))
        except Exception:
            tr = False
        out.append(
            AssertionHit(
                assertion_id=a.id,
                triggered=tr,
                domain=a.domain,
                polarity=a.polarity,
            )
        )
    return out
