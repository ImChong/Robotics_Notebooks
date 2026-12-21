"""Build the first paragraph of a detail page from its own primary resources.

The Markdown is a derived view. Never promote the general bibliography, search
results, linked wiki pages, or a third-party implementation to project links.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from check_project_nodes import resource_url, values
from original_reading import READING_DONE, reading_status
from utils.markdown import strip_code_blocks

PREFIX = "**相关链接：**"
# Order also determines which label wins when two fields name the same URL.
FIELDS = {
    "项目主页": ("project", "project_page", "project_url", "official_url"),
    "arXiv": ("arxiv", "paper", "papers"),
    "DOI": ("doi",),
    "OpenReview": ("openreview",),
    "论文": ("paper_url", "pdf"),
    "GitHub": (),
    "GitLab": (),
    "代码": ("code", "code_v2", "official_repo", "github", "repo"),
    "官方文档": ("docs",),
    "数据集": ("dataset",),
    "模型权重": ("weights", "model", "models"),
    "搭建教程": ("tutorial",),
    "官方评测": (),
    "专利原文": ("patent",),
    "原文": ("original_url",),
}
PUBLICATIONS = {"论文", "DOI", "arXiv", "OpenReview"}
# Only metadata labels, never e.g. the first URL in a paper's reference list.
ROLES = {
    "项目主页": "项目页 项目主页 官方项目页 官方项目主页 官网 官方站点 主页 Homepage 官方入口 主链接 项目与代码 代码/项目 项目/代码 项目/论文链接 论文/项目 项目主页与代码 论文与代码",
    "论文": "论文 论文链接 原论文 预印本 arXiv DOI OpenReview PDF",
    "代码": "代码 官方代码 官方仓库 代码仓库 官方代码仓库 源码 官方源码 官方项目仓库 仓库 GitHub 代码/仓库",
    "官方文档": "官方文档 文档",
    "搭建教程": "搭建教程",
    "数据集": "数据集 官方数据集 官方数据页",
    "模型权重": "权重 模型权重",
}
ROLE = {name: kind for kind, names in ROLES.items() for name in names.split()}
ROLE.update({"arXiv 链接": "论文", "DOI / 原文": "论文", "项目页 / 原文": "项目主页"})
ARCHIVE_DEFAULT = {
    "papers": "论文",
    "repos": "代码",
    "datasets": "数据集",
    "sites": "项目主页",
    "courses": "项目主页",
}
URL = re.compile(r"""https?://[^\s<>()\[\]`'"，。；、（）【】|]+""")
ARXIV = re.compile(r"((?:0[7-9]|[1-9]\d)(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?")
DOI = re.compile(r"10\.\d{4,9}/\S+", re.I)
INTRO_LINK = re.compile(r"\[([^\]\n]{1,35})\]\((https?://[^)\s]+)\)")
TABLE = re.compile(r"^\| *\**([^|*\n]{1,20}?) *\** *\|([^|\n]+)\|", re.M)
FIELD = re.compile(r"^- \*\*([^*\n：:]+)[：:]?\*\*[：:]? *(.*)$", re.M)
UNAVAILABLE = re.compile(
    r"(?<!非)占位|仅(?:有|含|包含|列)?\s*(?:空仓|README)|"
    r"未验证|未核实|访问失败|待发布|未发布|非官方(?!认证)|第三方实现|勿与|同名仓库|无官方|未开源|coming soon|(?<![\w/-])404\b",
    re.I,
)
MEDIA = {
    "mp.weixin.qq.com",
    "x.com",
    "twitter.com",
    "youtu.be",
    "youtube.com",
}
IGNORE = {
    "reddit.com",
    "discord.gg",
    "arxiv-sanity.com",
    "imchong.github.io",
}


@cache
def _unavailable_urls() -> set[str]:
    """Keep builds offline and deterministic. Do not hide links on transient errors."""
    path = Path(__file__).resolve().parents[1] / "schema" / "unavailable-resources.json"
    return {url.rstrip("/") for url in json.loads(path.read_text(encoding="utf-8"))["http_404"]}


def _resource(kind: str, value: str, *, published: bool = False) -> tuple[str, str] | None:
    """Validate an explicit URL or a paper identifier, then label by destination."""
    if kind == "arXiv" and ARXIV.fullmatch(value):
        value = "https://arxiv.org/abs/" + value
    elif kind == "DOI" and DOI.fullmatch(value):
        value = "https://doi.org/" + value
    elif kind == "OpenReview" and re.fullmatch(r"[a-zA-Z0-9_-]{8,}", value):
        value = "https://openreview.net/forum?id=" + value
    value = value.replace(r"\_", "_")
    if not URL.fullmatch(value) or re.search(
        r"\\|[{}\x00-\x1f]|(?:^|/)(?:TODO|TBD|XXXX+|placeholder)(?:[./]|$)|\.\.\.|…", value, re.I
    ):
        return None
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").removeprefix("www.")
        if parts.username is not None or parts.port not in (None, 80, 443):
            return None
    except ValueError:
        return None
    if (
        not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", host)
        or host in IGNORE
        or value.rstrip("/") in _unavailable_urls()
        or re.search(r"(^|\.)example\.(com|org|net)$|\.(invalid|test|example|local)$", host)
    ):
        return None
    # The post itself may be the publisher's original. Ignore social links in prose.
    if host in MEDIA:
        if not (published and kind in {"项目主页", "原文"} and parts.path.strip("/")):
            return None
        kind = "原文"
    path = parts.path.strip("/")
    if host == "arxiv.org" and not path and kind == "项目主页":
        return kind, value
    if host in {"arxiv.org", "export.arxiv.org"}:
        match = ARXIV.fullmatch(re.sub(r"^(?:abs|pdf|html)/", "", path).removesuffix(".pdf"))
        if not match or (match[1][:4] >= "1501" and len(match[1]) != 10):
            return None
        return "arXiv", "https://arxiv.org/abs/" + match[1]
    if kind == "arXiv":
        return None
    if host in {"doi.org", "dx.doi.org"}:
        if not DOI.fullmatch(path):
            return None
        kind = "DOI" if kind != "代码" else kind
    elif kind == "DOI":
        return None
    elif host == "openreview.net":
        if path not in ("forum", "pdf") or not re.search(r"(?:^|&)id=[\w-]+", parts.query):
            return None
        kind = "OpenReview"
    elif kind == "OpenReview":
        return None
    elif host in {"github.com", "gitlab.com"}:
        if not re.match(r"^[\w.-]+/[\w.-]+(?:/|$)", path) or path.lower().startswith(
            (
                "imchong/robotics_notebooks",
                "imchong/robot_learning_paper_notebooks",
                "owner/repo",
                "orgs/",
                "topics/",
                "search/",
            )
        ):
            return None
        if kind not in ("官方文档", "搭建教程", "数据集", "模型权重"):
            kind = "GitHub" if host == "github.com" else "GitLab"
    elif host == "huggingface.co" and path.startswith("datasets/"):
        kind = "数据集"
    elif (
        host == "huggingface.co"
        and kind == "项目主页"
        and re.fullmatch(r"[\w.-]+/[\w.-]+(?:/tree/[\w.-]+)?", path)
        and not path.startswith(("join/", "learn/", "docs/", "spaces/", "collections/", "orgs/"))
    ):
        kind = "模型权重"
    elif host == "anonymous.4open.science":
        kind = "代码"
    elif (
        kind == "代码"
        and host not in {"atomgit.com", "gitcode.com", "huggingface.co", "zenodo.org", "simtk.org"}
        and not host.startswith("gitlab.")
    ):
        kind = "项目主页"
    elif host in {"proceedings.mlr.press", "openaccess.thecvf.com", "proceedings.neurips.cc"}:
        kind = "论文"
    elif host == "patents.google.com":
        kind = "专利原文"
    elif kind == "项目主页" and path.lower().endswith(".pdf"):
        kind = "原文"
    return kind, value


def _archive_fields(
    path: Path, meta: Mapping[str, object], body: str, root: Path
) -> Iterator[tuple[str, str]]:
    slug = path.stem.replace("-", "_")
    entity = path.parent.name == "entities"
    originals = values(meta.get("original"))
    if len(originals) > 1:
        originals = [
            entry
            for entry in originals
            if Path(entry).stem == path.stem
            or (not entity and Path(entry).stem.replace("-", "_").startswith(slug + "_"))
        ]
    if len(originals) != 1:
        return
    source = (path.parent / originals[0]).resolve()
    folder = source.parent.name
    if (
        source.parent.parent != (root / "sources").resolve()
        or source.suffix != ".md"
        or folder not in ARCHIVE_DEFAULT
        or reading_status(source) != READING_DONE
    ):
        return
    # A method can have many implementations. Only its own archived primary paper
    # is eligible, and it must also be explicitly cited by the page.
    stem = source.stem.replace("-", "_").lower()
    dedicated = stem == slug or stem.startswith(slug + "_") or stem.endswith("_" + slug)
    if not entity and (
        folder != "papers"
        or not dedicated
        or "survey" in source.stem
        or path.parent.name not in {"methods", "concepts", "formalizations"}
    ):
        return
    header = source.read_text(encoding="utf-8").split("\n## ", 1)[0]
    needs_citation = False
    if entity and not path.name.startswith("paper-") and not dedicated:
        # An entity may have read another project's archive, e.g. a vendor
        # citing an SDK. The archive must identify this entity in its own right.
        heading = header.split("\n", 1)[0]
        name = slug.removeprefix("dataset_").removeprefix("cn_os_").removesuffix("_project")
        matches_title = name.replace("_", "") in re.sub(r"[^a-z0-9]", "", heading.lower())
        if folder == "courses" or (path.parent / (stem.replace("_", "-") + ".md")).is_file():
            return
        needs_citation = folder in {"sites", "repos"} and not matches_title
        if folder == "papers" and not matches_title:
            if not set(values(meta.get("tags"))) & {
                "paper",
                "dataset",
                "model",
                "repo",
                "framework",
            }:
                return
    for name, text in FIELD.findall(header):
        role = ROLE.get(name)
        if name in {
            "原文",
            "一手链接",
            "链接",
            "URL",
            "Link",
            "原始链接",
            "一手原文",
            "固定原文",
            "原始资料",
            "固定一手入口",
            "入口",
            "主入口",
            "官方链接",
        }:
            role = ARCHIVE_DEFAULT[folder]
        # Later clauses often describe a previous URL or additional docs.
        primary = text.split("；", 1)[0]
        if not role or UNAVAILABLE.search(URL.sub("", primary)):
            continue
        urls = list(dict.fromkeys(URL.findall(primary)))
        if len(urls) != 1:
            continue
        url = urls[0]
        if not entity:
            if role != "论文":
                continue
            paper = _resource(role, url)
            if not paper or not (url in body or paper[1] in body or originals[0] in body):
                continue
        if role == "代码":
            # A pinned README verifies the repository; prefer its landing page
            # only if that exact repository is also cited on this node.
            pinned = re.match(
                r"https://(?:raw.githubusercontent.com|github.com)/([\w.-]+/[\w.-]+)/", url
            )
            if pinned and (repo := "https://github.com/" + pinned[1]) in body:
                url = repo
        if needs_citation and url not in body:
            continue
        if role == "代码" and not re.match(
            r"https?://(?:github\.com|gitlab\.com|anonymous\.4open\.science)/", url
        ):
            continue
        if role == "论文" and ".github.io/" in url and not url.endswith(".pdf"):
            role = "项目主页"
        yield role, url


def _entity_fields(path: Path, body: str) -> Iterator[tuple[str, str]]:
    if path.parent.name != "entities":
        return
    main = re.split(
        r"^## (?:关联页面|推荐继续阅读|参考来源)", strip_code_blocks(body), 1, flags=re.M
    )[0]
    lead = main.split("\n## ", 1)[0]
    for line in lead.splitlines():
        if UNAVAILABLE.search(URL.sub("", line)):
            continue
        for label, url in INTRO_LINK.findall(line):
            if label in ROLE:
                yield ROLE[label], url
            elif label == "官方评测" and not INTRO_LINK.sub("", line).strip(" ·"):
                yield "官方评测", url
            elif label == "官方介绍":
                yield "项目主页", url
            elif label.endswith("数据卡") and url.startswith("https://huggingface.co/datasets/"):
                yield "数据集", url
            elif path.name.startswith("paper-") and label.lower().startswith(("arxiv", "doi:")):
                yield "论文", url
    for label, text in TABLE.findall(main):
        if UNAVAILABLE.search(URL.sub("", text)):
            continue
        urls = list(dict.fromkeys(URL.findall(text)))
        if len(urls) == 1 and label in ROLE:
            yield ROLE[label], urls[0]
        elif (
            path.name.startswith("paper-") and len(urls) == 1 and label in {"出处", "原文", "链接"}
        ):
            if re.match(r"https?://(?:doi.org|arxiv.org)/", urls[0]):
                yield "论文", urls[0]
            elif ".github.io/" in urls[0]:
                yield "项目主页", urls[0]
        elif label == "项目页 / 原文" and len(urls) == 2:
            yield "项目主页", urls[0]
            yield "论文", urls[1]
        elif label in ROLE and len(urls) > 1:
            for name, url in INTRO_LINK.findall(text):
                if name in ROLE:
                    yield ROLE[name], url
    if path.name.startswith("patent-"):
        for match in re.finditer(
            r"https://patents\.google\.com/patent/([A-Za-z0-9]+)/(?:zh|en)", main
        ):
            if match[1].lower() in path.stem:
                yield "专利原文", match[0]


def _unavailable_repo(url: str, body: str) -> bool:
    for line in body.splitlines():
        if url.rstrip("/") in line:
            # Ignore digits in IDs and qualifiers about other linked resources.
            for part in re.split(r"[；。]", line):
                if url.rstrip("/") in part and UNAVAILABLE.search(URL.sub("", part)):
                    return True
    return False


def detail_resources(
    path: Path, meta: Mapping[str, object], body: str, root: Path
) -> list[tuple[str, str]]:
    """Prefer declared identity over legacy evidence. Ambiguous inferences stay out."""
    declared = [
        (kind, url)
        for kind, keys in FIELDS.items()
        for key in keys
        for url in values(meta.get(key))
    ]
    for url in values(meta.get("url")):
        declared.append(("论文" if path.name.startswith("paper-") else "项目主页", url))
    published = path.parent.name == "entities" and bool(meta.get("original"))
    seen: set[str] = set()
    grouped: dict[str, list[str]] = {}
    for level, candidates in enumerate(
        (declared, _entity_fields(path, body), _archive_fields(path, meta, body, root))
    ):
        batch: dict[str, dict[str, str]] = {}
        for role, raw in candidates:
            resource = _resource(role, raw, published=published and level == 0)
            if not resource:
                continue
            kind, url = resource
            if level and (
                kind in grouped or (kind in PUBLICATIONS and PUBLICATIONS.intersection(grouped))
            ):
                continue
            if level and "awesome" in url.lower() and "awesome" not in path.stem:
                continue
            if kind in ("GitHub", "GitLab") and _unavailable_repo(url, body):
                continue
            key = resource_url(url)
            if key and key not in seen:
                batch.setdefault(kind, {}).setdefault(key, url)
        for kind, entries in batch.items():
            if level and len(entries) > 1:
                continue
            for key, url in entries.items():
                if key not in seen:
                    grouped.setdefault(kind, []).append(url)
                    seen.add(key)
    return [
        (kind if len(urls) == 1 else f"{kind} {i}", url)
        for kind in FIELDS
        if (urls := grouped.get(kind))
        for i, url in enumerate(urls, 1)
    ]


def with_resource_links(path: Path, meta: Mapping[str, object], body: str, root: Path) -> str:
    if body.startswith(PREFIX):
        return body
    links = detail_resources(path, meta, body, root)
    if not links:
        return body
    # Some historical leads end the title with a parenthesized resource list.
    # Only collapse that exact list when every target is already on the new row.
    lead, sep, rest = body.partition("\n")
    targets = {url for _, url in links}

    def repeated(url: str) -> bool:
        if url in targets:
            return True
        paper = _resource("论文", url)
        return bool(paper and paper[0] == "arXiv" and paper[1] in targets)

    def collapse(m: re.Match[str]) -> str:
        return "" if all(repeated(url) for _, url in INTRO_LINK.findall(m[0])) else m[0]

    lead = re.sub(
        r"(?:，\[(?:arXiv:[\d.v]+|项目页|代码|GitHub)\]\(https?://[^)\s]+\)){2,}(?=）)",
        collapse,
        lead,
    )
    # Some pages already have a standalone row with paper HTML/PDF variants.
    # Preserve extra links and leave paragraphs with any prose untouched.
    existing = INTRO_LINK.findall(lead)
    if existing and not INTRO_LINK.sub("", lead).strip(" ·"):
        lead = " · ".join(match[0] for match in INTRO_LINK.finditer(lead) if not repeated(match[2]))
    body = lead + sep + rest if lead else rest.lstrip("\n")
    row = " · ".join(f"[{label}]({url})" for label, url in links)
    return f"{PREFIX} {row}\n\n{body}"
