"""从论文、项目的署名字段提取个人贡献者。只读本地资料，不从正文或引用猜测作者。"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from check_project_nodes import ARXIV, paper_ids, values
from search_indexing import parse_frontmatter
from utils.markdown import strip_code_blocks

# 节点核心信息表、原文归档的元数据行。避免匹配“作者单位”“作者指出”等。
_BYLINE = re.compile(
    r"^[|* \t-]*(?:(?:论文|项目|主要|第一|通讯)?作者|authors?)"
    r"(?P<combined>\s*(?:与|及|[/／])\s*(?:机构|单位|团队))?"
    r"[ \t*]*(?:[：:]|\|)[ \t*]*(?P<value>[^|\n]+)\|?[ \t]*$",
    re.I | re.M,
)
_ORGANIZATION = re.compile(
    r"\b(?:team|group|labs?|research|university|college|institute|robotics|technolog(?:y|ies)|"
    r"collaboration|consortium|contributors|project|community|foundation|inc|ltd|"
    r"technical staff|telecom|intelligence|deepmind|google|eth|uc|université|politecnico)\b|"
    r"团队|大学|学院|公司|机构|社区|组织|项目|实验室|研究|作者|开发|维护|贡献|未知|未列|不详|佚名|科技|署名|单位|通讯|独立|工作|论文|详见|名单|分组|前.{1,2}位",
    re.I,
)
# 拉丁字母姓名保留连字符、撇号、中间名缩写。单个英文词常为组织或仓库账号。
_WORD = r"[^\W\d_](?:[^\W\d_]|[.'-])*"
_FULL_NAME = re.compile(rf"{_WORD}(?: {_WORD}){{1,6}}")
_CJK = re.compile(r"[\u3400-\u9fff]")
_AI_WORD = re.compile(r"\bai\b", re.I)
_AI_ORGANIZATION_PHRASE = re.compile(
    r"\b(?:physical|embodied|artificial|open|generative|generalist)\s+ai\b", re.I
)


def _is_ai_organization(name: str) -> bool:
    """Treat the AI abbreviation as an organization clue, but preserve the surname Ai.

    Only an exact title-case Ai at a name boundary can be a person. Ambiguous
    organization phrases and middle-position tokens remain conservative.
    """
    matches = list(_AI_WORD.finditer(name))
    if not matches:
        return False
    if len(matches) != 1 or _AI_ORGANIZATION_PHRASE.search(name):
        return True
    match = matches[0]
    return match.group() != "Ai" or not (match.start() == 0 or match.end() == len(name))



def _names(value: str, *, combined: bool = False) -> list[str]:
    value = unicodedata.normalize("NFKC", value).replace("’", "'")
    value = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"\([^()]*\)", "", value)  # 先去掉含分隔符的单位与贡献脚注
    value = re.split(r"。|[;,]\s*(?:单位|机构|详细|前[一二三四五六七八九十\d]+位)", value, 1)[0]
    if combined:
        value = re.split(r"等|;", value, 1)[0]
    names = []
    for part in re.split(r"[,;、/&]|\s+and\s+|[和与及]", value):
        part = re.sub(
            r"^(?:(?:共同一作|第一作者|通讯作者|通讯|项目负责人|末位|另含|含)[: ]*|and )",
            "",
            part.strip(),
        )
        part = re.sub(
            r"(?:等.*|\bet al\.?|共同一作|通讯|教授)$", "", part.strip(" 。."), flags=re.I
        )
        name = " ".join(part.strip(" *†‡✉\\0123456789").split())
        if not name or _ORGANIZATION.search(name) or _is_ai_organization(name):
            continue
        if _CJK.search(name):
            # 英文署名后常跟随中文机构、备注，避免把“清华”等简称当作姓名。
            if (
                name in value.partition(";")[2] and re.search("[a-zA-Z]", value)
            ) or not re.fullmatch(r"[\u3400-\u9fff]{2,4}", name):
                continue
        elif not _FULL_NAME.fullmatch(name) or (
            name.isupper() and all(len(w) <= 3 for w in name.split())
        ):
            continue
        names.append(name)
    return names


def _bylines(text: str) -> list[str]:
    return [
        name
        for match in _BYLINE.finditer(text)
        for name in _names(match["value"], combined=bool(match["combined"]))
    ]


def _declared(meta: dict[str, Any]) -> list[str]:
    return [
        name for item in values(meta.get("authors", meta.get("author"))) for name in _names(item)
    ]


def node_authors(page: Path, body: str, meta: dict[str, Any], sources_dir: Path) -> list[str]:
    """显式 authors 优先。否则合并节点与对应原文的具名作者，忽略其他参考资料。"""
    if "authors" in meta or "author" in meta:
        return _declared(meta)

    ids = paper_ids(meta)
    originals = values(meta.get("original"))
    if (
        originals
        and all(
            Path(entry).parent.name in {"blogs", "talks", "videos", "courses"}
            for entry in originals
        )
        and not ids
        and not meta.get("code")
    ):
        return []

    names = _bylines(strip_code_blocks(body.split("\n## 参考", 1)[0]))
    # 历史节点的 original 有时只记录复核笔记，另有标明同一 arXiv 号的论文归档。
    entries = dict.fromkeys(originals + (values(meta.get("sources")) if ids else []))
    root = sources_dir.resolve()
    for entry in entries:
        path = (page.parent / entry).resolve()
        if (
            path.parent.parent != root
            or path.parent.name not in {"papers", "repos", "sites"}
            or path.suffix != ".md"
            or not path.is_file()
        ):
            continue
        header = path.read_text(encoding="utf-8").split("\n## ", 1)[0]
        if "作者" not in header and "author" not in header.lower():
            continue
        source_ids = set(ARXIV.findall(header))
        if entry not in originals or len(originals) > 1 or (ids and source_ids):
            if len(ids) != 1 or source_ids != ids:
                continue
        names.extend(_declared(parse_frontmatter(header)) or _bylines(header))
    return names
