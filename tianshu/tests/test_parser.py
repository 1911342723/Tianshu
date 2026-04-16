"""Parser 基础冒烟测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tianshu.ziwei import parse_wenmo_md, PalaceName, SihuaType


DATA = ROOT / "data" / "raw"


def test_yan_parses():
    ch = parse_wenmo_md(DATA / "yan.md")
    assert ch.subject_id == "yan"
    assert ch.birth.gender == "男"
    assert len(ch.palaces) == 12
    # 命宫 should exist and contain 天机 + 巨门
    ming = ch.palaces[PalaceName.MING]
    assert ming.has_star("天机")
    assert ming.has_star("巨门")
    # 巨门 should have 生年权
    jumen = ming.find_star("巨门")
    assert jumen is not None
    assert any(sh.type == SihuaType.QUAN for sh in jumen.sihua)


def test_fang_parses():
    ch = parse_wenmo_md(DATA / "fang.md")
    assert ch.subject_id == "fang"
    assert ch.birth.gender == "女"
    assert len(ch.palaces) == 12
    # 夫妻宫应该含天同 + 右弼 + 天钺
    fuqi = ch.palaces[PalaceName.FUQI]
    assert fuqi.has_star("天同")
    assert fuqi.has_star("右弼")
    assert fuqi.has_star("天钺")


def test_major_periods():
    # 用方.md 测（颜.md 源文件只有部分大限）
    ch = parse_wenmo_md(DATA / "fang.md")
    assert len(ch.major_periods) == 12
    p1 = ch.major_periods[0]
    assert p1.index == 1
    assert p1.start_age_xu == 2
    assert p1.end_age_xu == 11
    assert len(p1.flows) == 10
    # 大限四化应该被解析
    assert len(p1.sihua) == 4
    # 颜.md 虽不完整但应至少能解析 5 个大限
    yan = parse_wenmo_md(DATA / "yan.md")
    assert len(yan.major_periods) >= 5
    assert yan.major_periods[0].start_age_xu == 2
    assert len(yan.major_periods[0].flows) == 10


def test_sihua_parse():
    ch = parse_wenmo_md(DATA / "yan.md")
    # 夫妻宫太阴应该有生年科 + 自化忌
    fuqi = ch.palaces[PalaceName.FUQI]
    taiyin = fuqi.find_star("太阴")
    assert taiyin is not None
    types = {(sh.source.value, sh.type.value) for sh in taiyin.sihua}
    assert ("生年", "科") in types
    assert ("离心自化", "忌") in types


if __name__ == "__main__":
    test_yan_parses()
    test_fang_parses()
    test_major_periods()
    test_sihua_parse()
    print("All tests passed.")
