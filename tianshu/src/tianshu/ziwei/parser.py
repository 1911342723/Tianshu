"""文墨天机 Markdown 命盘解析器。

解析 f:\\test\\颜.md、方.md 这种导出格式为结构化 Chart 对象。
这是 Phase 0 的核心：让我们用真实数据立刻开始研究。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from tianshu.ziwei.schema import (
    Brightness,
    BirthInfo,
    Chart,
    Flow,
    MajorPeriod,
    Palace,
    PalaceName,
    Sihua,
    SihuaSource,
    SihuaType,
    Star,
    StarKind,
)


# 清理 md 中的树形装饰字符
_TREE_CHARS = "│├└─┏┓┃ \t"


def _strip_tree(line: str) -> str:
    """去掉行首的树形装饰符号，只保留内容。"""
    s = line
    while s and s[0] in _TREE_CHARS:
        s = s[1:]
    return s


# 星名 + 庙旺 + 四化的 token 解析
_STAR_TOKEN = re.compile(
    r"^([\u4e00-\u9fa5]+?)"                     # 星名
    r"(?:\[(庙|旺|得|利|平|不|陷)\])?"              # 庙旺
    r"((?:\[[^\[\]]+\])*)"                      # 四化若干
    r"$"
)


def _parse_sihua_token(tag: str) -> Optional[Sihua]:
    """解析形如 '生年禄'、'↓忌'、'↑科' 的四化 tag。"""
    # 去掉 [ ]
    t = tag.strip("[]")
    if not t:
        return None
    # 生年 X
    m = re.match(r"^生年(禄|权|科|忌)$", t)
    if m:
        return Sihua(type=SihuaType(m.group(1)), source=SihuaSource.SHENG_NIAN)
    # ↓ X → 离心自化
    m = re.match(r"^↓(禄|权|科|忌)$", t)
    if m:
        return Sihua(type=SihuaType(m.group(1)), source=SihuaSource.LI_XIN)
    # ↑ X → 向心自化
    m = re.match(r"^↑(禄|权|科|忌)$", t)
    if m:
        return Sihua(type=SihuaType(m.group(1)), source=SihuaSource.XIANG_XIN)
    return None


def _parse_star_field(s: str, kind: StarKind) -> list[Star]:
    """解析 "武曲[旺][↓科],天府[庙]" 这样的字段。"""
    s = s.strip()
    if not s or s == "无":
        return []
    out: list[Star] = []
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        m = _STAR_TOKEN.match(token)
        if not m:
            # 容错：一些小星可能不带方括号
            name = token
            brightness = None
            sihua_raw = ""
        else:
            name, brightness_s, sihua_raw = m.group(1), m.group(2), m.group(3) or ""
            brightness = Brightness(brightness_s) if brightness_s else None

        sihua_list: list[Sihua] = []
        # 所有额外的 [...] 作为四化 token
        for tag in re.findall(r"\[([^\[\]]+)\]", sihua_raw):
            sh = _parse_sihua_token(f"[{tag}]")
            if sh:
                sihua_list.append(sh)

        out.append(Star(name=name, kind=kind, brightness=brightness, sihua=sihua_list))
    return out


# 宫位头：├子女宫[甲子]  /  ├官禄宫[己未][身宫]  /  └财帛宫[癸亥][来因]
_PALACE_HEADER = re.compile(
    r"([\u4e00-\u9fa5]{1,3}?宫|命\s*宫)\[([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])\]"
    r"(\[身宫\])?(\[来因\])?"
)


def _normalize_palace_name(raw: str) -> PalaceName:
    """把"命  宫"这种形式规范化。"""
    raw = re.sub(r"\s+", "", raw)
    return PalaceName(raw)


def _parse_basic_info(block_lines: list[str]) -> BirthInfo:
    info = {}
    for line in block_lines:
        s = _strip_tree(line)
        if ":" not in s and "：" not in s:
            continue
        key, _, val = re.split(r"[:：]", s, maxsplit=1)[0:3] if False else s.partition(":")
        if not _:
            key, _, val = s.partition("：")
        info[key.strip()] = val.strip()

    gender = info.get("性别", "男")

    # 身宫分支 + 命主/身主
    body_branch = None
    body_master = None
    life_master = None
    footer = info.get("身主") or ""
    m_body = re.search(r"身宫\s*[:：]?\s*([子丑寅卯辰巳午未申酉戌亥])", " ".join(block_lines))
    if m_body:
        body_branch = m_body.group(1)
    m_life = re.search(r"命主\s*[:：]?\s*([\u4e00-\u9fa5]+)", " ".join(block_lines))
    if m_life:
        life_master = m_life.group(1).split(";")[0].strip()
    m_bm = re.search(r"身主\s*[:：]?\s*([\u4e00-\u9fa5]+)", " ".join(block_lines))
    if m_bm:
        body_master = m_bm.group(1).split(";")[0].strip()

    return BirthInfo(
        gender=gender,  # type: ignore[arg-type]
        solar_time=info.get("钟表时间"),
        true_solar_time=info.get("真太阳时"),
        lunar_time=info.get("农历时间"),
        four_pillars=info.get("节气四柱") or info.get("非节气四柱"),
        wuxing_ju=info.get("五行局数"),
        body_master=body_master,
        life_master=life_master,
        body_palace_branch=body_branch,
    )


def _parse_palaces(all_lines: list[str]) -> dict[PalaceName, Palace]:
    """第二遍扫描：按宫位头切分、解析每个宫。"""
    palaces: dict[PalaceName, Palace] = {}

    # 找到"命盘十二宫"与"大限流年信息"之间的区域
    start = end = None
    for i, line in enumerate(all_lines):
        s = _strip_tree(line)
        if "命盘十二宫" in s and start is None:
            start = i
        elif "大限流年信息" in s:
            end = i
            break
    if start is None:
        raise ValueError("未找到『命盘十二宫』段")
    if end is None:
        end = len(all_lines)

    # 在这段里，按宫位头切块
    region = all_lines[start:end]
    palace_starts: list[int] = []
    for i, line in enumerate(region):
        s = _strip_tree(line)
        if _PALACE_HEADER.search(s):
            palace_starts.append(i)
    palace_starts.append(len(region))

    for k in range(len(palace_starts) - 1):
        lo, hi = palace_starts[k], palace_starts[k + 1]
        block = region[lo:hi]
        header = _strip_tree(block[0])
        m = _PALACE_HEADER.search(header)
        if not m:
            continue
        raw_name, stem, branch, body_tag, laiyin_tag = m.groups()
        pname = _normalize_palace_name(raw_name)

        main_stars: list[Star] = []
        aux_stars: list[Star] = []
        minor_stars: list[Star] = []
        shensha: list[str] = []
        mp_range: Optional[tuple[int, int]] = None

        in_shensha = False
        for raw in block[1:]:
            s = _strip_tree(raw)
            if not s:
                in_shensha = False
                continue
            if s.startswith("主星"):
                main_stars = _parse_star_field(s.split(":", 1)[1] if ":" in s else s.split("：", 1)[1], StarKind.MAIN)
                in_shensha = False
            elif s.startswith("辅星"):
                field = s.split(":", 1)[1] if ":" in s else s.split("：", 1)[1]
                aux_stars = _parse_star_field(field, StarKind.AUX_LUCKY)
                in_shensha = False
            elif s.startswith("小星"):
                field = s.split(":", 1)[1] if ":" in s else s.split("：", 1)[1]
                minor_stars = _parse_star_field(field, StarKind.MINOR)
                in_shensha = False
            elif s.startswith("神煞"):
                in_shensha = True
            elif s.startswith("大限"):
                mm = re.search(r"(\d+)\s*~\s*(\d+)\s*虚岁", s)
                if mm:
                    mp_range = (int(mm.group(1)), int(mm.group(2)))
                in_shensha = False
            elif s.startswith("限流叠宫") or s.startswith("小限") or s.startswith("流年"):
                in_shensha = False
                continue
            elif in_shensha:
                if ":" in s or "：" in s:
                    _, _, val = re.split(r"[:：]", s, maxsplit=1) if False else s.partition(":")
                    if not val:
                        _, _, val = s.partition("：")
                    shensha.append(val.strip())

        palaces[pname] = Palace(
            name=pname,
            stem=stem,
            branch=branch,
            is_body_palace=bool(body_tag),
            is_laiyin_palace=bool(laiyin_tag),
            main_stars=main_stars,
            aux_stars=aux_stars,
            minor_stars=minor_stars,
            shensha=shensha,
            major_period_range=mp_range,
        )
    return palaces


# 大限段落头：├第1大限[乙卯]
_MP_HEADER = re.compile(r"第(\d+)大限\[([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])\]")
_MP_RANGE = re.compile(r"起止年份\s*[:：]\s*(\d{4})年\((\d+)虚岁\)\s*~\s*(\d{4})年\((\d+)虚岁\)")
_MP_SIHUA = re.compile(r"大限四化\s*[:：]\s*([\u4e00-\u9fa5禄权科忌,,]+)")
_FLOW_HEADER = re.compile(r"(\d{4})年\[([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])\]\((\d+)虚岁\)")
_FLOW_GANZHI = re.compile(r"命宫干支\s*[:：]\s*([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])")
_FLOW_SIHUA = re.compile(r"流年四化\s*[:：]\s*([\u4e00-\u9fa5禄权科忌,,]+)")


def _parse_sihua_list(raw: str) -> list[tuple[SihuaType, str]]:
    """解析 '廉贞禄,破军权,武曲科,太阳忌' 这样的列表。"""
    out = []
    for token in re.split(r"[,，]", raw.strip()):
        token = token.strip()
        if not token:
            continue
        m = re.match(r"^([\u4e00-\u9fa5]+)(禄|权|科|忌)$", token)
        if m:
            out.append((SihuaType(m.group(2)), m.group(1)))
    return out


def _parse_major_periods(all_lines: list[str]) -> list[MajorPeriod]:
    # 找到大限流年段
    start = None
    for i, line in enumerate(all_lines):
        if "大限流年信息" in _strip_tree(line):
            start = i
            break
    if start is None:
        return []

    periods: list[MajorPeriod] = []
    current: Optional[MajorPeriod] = None
    current_flow: Optional[dict] = None  # 临时字典，便于增量填充

    for raw in all_lines[start + 1:]:
        s = _strip_tree(raw)
        if not s:
            continue
        # 大限头
        m = _MP_HEADER.search(s)
        if m and "起止" not in s:
            if current:
                # 关闭上一个流年
                if current_flow:
                    current.flows.append(Flow(**current_flow))
                    current_flow = None
                periods.append(current)
            idx, stem, branch = m.groups()
            current = MajorPeriod(
                index=int(idx),
                palace_ganzhi=stem + branch,
                start_year=0, end_year=0,
                start_age_xu=0, end_age_xu=0,
            )
            continue
        if current is None:
            continue
        # 大限范围
        m = _MP_RANGE.search(s)
        if m:
            current.start_year = int(m.group(1))
            current.start_age_xu = int(m.group(2))
            current.end_year = int(m.group(3))
            current.end_age_xu = int(m.group(4))
            continue
        # 大限四化
        m = _MP_SIHUA.search(s)
        if m:
            current.sihua = _parse_sihua_list(m.group(1))
            continue
        # 流年头
        m = _FLOW_HEADER.search(s)
        if m:
            if current_flow:
                current.flows.append(Flow(**current_flow))
            current_flow = {
                "year": int(m.group(1)),
                "year_ganzhi": m.group(2) + m.group(3),
                "age_xu": int(m.group(4)),
                "palace_ganzhi": "",
                "sihua": [],
            }
            continue
        # 流年命宫干支
        if current_flow is not None:
            m = _FLOW_GANZHI.search(s)
            if m:
                current_flow["palace_ganzhi"] = m.group(1) + m.group(2)
                continue
            m = _FLOW_SIHUA.search(s)
            if m:
                current_flow["sihua"] = _parse_sihua_list(m.group(1))
                continue

    if current:
        if current_flow:
            current.flows.append(Flow(**current_flow))
        periods.append(current)

    return periods


def parse_wenmo_md(path: str | Path, subject_id: Optional[str] = None) -> Chart:
    """把文墨天机的 .md 文件解析为 Chart。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    if subject_id is None:
        subject_id = path.stem

    # 1. 基本信息段
    bi_lines: list[str] = []
    in_bi = False
    for line in lines:
        s = _strip_tree(line)
        if "基本信息" in s:
            in_bi = True
            continue
        if in_bi:
            if "命盘十二宫" in s:
                break
            bi_lines.append(line)
    birth = _parse_basic_info(bi_lines)

    # 2. 十二宫
    palaces = _parse_palaces(lines)

    # 3. 大限流年
    periods = _parse_major_periods(lines)

    # 4. 生年干支（从四柱推）
    year_stem = year_branch = None
    if birth.four_pillars:
        mp = re.match(r"([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])", birth.four_pillars)
        if mp:
            year_stem, year_branch = mp.group(1), mp.group(2)

    return Chart(
        subject_id=subject_id,
        birth=birth,
        palaces=palaces,
        major_periods=periods,
        year_stem=year_stem,
        year_branch=year_branch,
    )
