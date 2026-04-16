"""基底率 / 命中率 / 2x2 列联表分析。

这是整个"命理科学化"研究的**最底层工具**。给定：
  - 一组命盘 charts（N 个人）
  - 一条断言（Chart -> bool 的条件函数）
  - 每个人的真实事件标签（bool）

我们算出 2x2 列联表并做 Fisher's exact：
                事件=1     事件=0
  断言=1         a          b
  断言=0         c          d

  命中率  = a / (a+b)       —— 断言说"有"，真有的比例
  基底率  = (a+c)/(a+b+c+d) —— 不看断言，人群中"有"的比例
  OR     = (a*d)/(b*c)     —— odds ratio
  p值    = Fisher exact

只有当 命中率 显著 > 基底率（且 OR>1, p<0.05），断言才"有信号"。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Sequence

from tianshu.ziwei.schema import Chart


@dataclass
class ContingencyTable:
    a: int  # 断言=1 事件=1
    b: int  # 断言=1 事件=0
    c: int  # 断言=0 事件=1
    d: int  # 断言=0 事件=0

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    @property
    def hit_rate(self) -> float:
        """命中率：条件成立时事件的比例。"""
        denom = self.a + self.b
        return self.a / denom if denom else float("nan")

    @property
    def base_rate(self) -> float:
        """基底率：整体人群中事件发生的比例。"""
        return (self.a + self.c) / self.n if self.n else float("nan")

    @property
    def lift(self) -> float:
        """提升度：命中率 / 基底率。"""
        br = self.base_rate
        return self.hit_rate / br if br and br > 0 else float("nan")

    @property
    def odds_ratio(self) -> float:
        if self.b == 0 or self.c == 0:
            return float("inf") if self.a * self.d > 0 else float("nan")
        return (self.a * self.d) / (self.b * self.c)

    def fisher_p(self) -> float:
        """双尾 Fisher exact p 值。"""
        try:
            from scipy.stats import fisher_exact
        except ImportError:
            return float("nan")
        _, p = fisher_exact([[self.a, self.b], [self.c, self.d]], alternative="two-sided")
        return float(p)

    def summary_dict(self) -> dict:
        return {
            **asdict(self),
            "n": self.n,
            "hit_rate": round(self.hit_rate, 4) if self.n else None,
            "base_rate": round(self.base_rate, 4) if self.n else None,
            "lift": round(self.lift, 4) if self.n else None,
            "odds_ratio": round(self.odds_ratio, 4) if self.n else None,
            "fisher_p": round(self.fisher_p(), 4),
        }


def assertion_vs_event(
    charts: Sequence[Chart],
    condition: Callable[[Chart], bool],
    events: Sequence[bool],
) -> ContingencyTable:
    """构建一条断言 vs 一个事件的 2x2 表。"""
    if len(charts) != len(events):
        raise ValueError("charts 与 events 长度必须一致")
    a = b = c = d = 0
    for chart, ev in zip(charts, events):
        try:
            cond = bool(condition(chart))
        except Exception:
            cond = False
        ev = bool(ev)
        if cond and ev:
            a += 1
        elif cond and not ev:
            b += 1
        elif not cond and ev:
            c += 1
        else:
            d += 1
    return ContingencyTable(a=a, b=b, c=c, d=d)


def evaluate_assertion_set(
    charts: Sequence[Chart],
    events_by_domain: dict[str, Sequence[bool]],
    assertions,  # list[Assertion]
) -> list[dict]:
    """对一组断言批量做基底率分析。

    events_by_domain: { domain_name: [bool per subject] }
    仅当 assertion.domain.value in events_by_domain 时才评估该断言。
    """
    results: list[dict] = []
    for a in assertions:
        dom = a.domain.value
        if dom not in events_by_domain:
            continue
        ct = assertion_vs_event(charts, a.condition, events_by_domain[dom])
        row = {
            "assertion_id": a.id,
            "description": a.description,
            "school": a.school,
            "domain": dom,
            "polarity": a.polarity.value,
            **ct.summary_dict(),
        }
        results.append(row)
    return results
