#!/usr/bin/env python3
"""
generate_link_graph.py — Wiki 内链图谱生成工具

扫描 wiki/ 与 roadmap/ 页面的内链，生成 exports/link-graph.json，
供 docs/graph.html 的 D3.js 渲染使用。

同时写入 exports/graph-stats.json（含 latest_wiki_nodes：按 git 历史中 wiki/roadmap
的首次加入日收集最近窗口内的 **新增** 节点；latest_wiki_node 为列表首项）。
git 不可用（浅克隆）时回退 log.md；再无命中则回退 frontmatter / mtime recency。

另写入 exports/wiki-activity.json（首页热力图 / 更新记录数据源）：按 git 提交
汇总每日 wiki/roadmap 触达（A=新增，M/R=维护）。浅克隆时回退 log.md。

输出格式：
  {
    "nodes": [
      {
        "id": "wiki/methods/mpc.md",
        "label": "MPC",
        "type": "method",
        "community": "community-model-based-control",
        "community_secondary": "community-reinforcement-learning",
        "institutions": ["nvidia"],
        "has_repo": true
      }
    ],
    "edge_format": "index",
    "edges": [[0, 17]],
    "communities": [{"id": "community-model-based-control", "label": "...", "size": 12}],
    "institutions": [{"id": "nvidia", "label": "英伟达（NVIDIA）", "size": 22}]
  }

边以 nodes 下标对写出（5.2 万条边由重复两个完整路径的 6.2 MB 降到约 0.6 MB），
前端加载器（docs/main.js 的 expandLinkGraph）读入后还原成 {"source", "target"}；
wiki-activity.json 同理：node_index 存每个节点一份元数据，days[].nodes 只存 [detail_id, action]
（docs/main.js 的 expandWikiActivity 还原）。

用法：
  python3 scripts/generate_link_graph.py
  make graph
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from check_project_nodes import is_project_node
from export_minimal import (
    collect_paths,
    extract_summary,
    page_has_repo_source,
    parse_frontmatter,
    parse_roadmap_stages,
    resolve_page_updated,
    strip_frontmatter,
)
from hub_authors import node_authors
from lint_wiki import has_section
from markdown_it import MarkdownIt
from original_reading import original_fully_read
from search_indexing import extract_summary as extract_plain_summary
from utils.community_labels import community_short_label, load_topics
from utils.markdown import (
    extract_internal_links as _extract_md_links,
)
from utils.markdown import (
    parse_frontmatter as parse_raw_frontmatter,
)
from utils.markdown import (
    parse_frontmatter_list,
)
from utils.paths import path_to_id
from utils.wiki_cache import wiki_stem_to_path

REPO_ROOT = Path(__file__).parent.parent
WIKI_DIR = REPO_ROOT / "wiki"
ROADMAP_DIR = REPO_ROOT / "roadmap"
REFERENCES_DIR = REPO_ROOT / "references"
TECH_MAP_DIR = REPO_ROOT / "tech-map"
SOURCES_DIR = REPO_ROOT / "sources"
GRAPH_CONTENT_DIRS = (WIKI_DIR, ROADMAP_DIR, REFERENCES_DIR, TECH_MAP_DIR)
_DEFAULT_GRAPH_CONTENT_DIRS = GRAPH_CONTENT_DIRS


def _active_graph_dirs() -> tuple[Path, ...]:
    if GRAPH_CONTENT_DIRS != _DEFAULT_GRAPH_CONTENT_DIRS:
        return GRAPH_CONTENT_DIRS
    return (
        REPO_ROOT / "wiki",
        REPO_ROOT / "roadmap",
        REPO_ROOT / "references",
        REPO_ROOT / "tech-map",
    )


OUT_PATH = REPO_ROOT / "exports" / "link-graph.json"
# 节点摘要单独下发（按 nodes 顺序的字符串数组）：占 link-graph gzip 的 53%，图谱首屏构图用不到
SUMMARIES_PATH = REPO_ROOT / "exports" / "link-graph-summaries.json"
MINI_GRAPH_PATH = REPO_ROOT / "exports" / "mini-graph.json"
STATS_PATH = REPO_ROOT / "exports" / "graph-stats.json"
ACTIVITY_PATH = REPO_ROOT / "exports" / "wiki-activity.json"
HUB_RANKINGS_PATH = REPO_ROOT / "exports" / "hub-rankings.json"
LOG_MD_PATH = REPO_ROOT / "log.md"
# log.md 正文中出现的 wiki / roadmap 相对路径（允许省略 .md，匹配至非标点为止）
# wiki 至少一层子目录；roadmap 为 roadmap/<file>.md（纵深路线与主路线）
WIKI_PATH_IN_LOG = re.compile(
    r"(?:wiki/(?:[\w./-]+/)+[\w./-]+|roadmap/[\w./-]+)(?:\.md)?",
    re.IGNORECASE,
)
# 反引号内的通配路径，如 `wiki/entities/paper-bfm-*.md` / `roadmap/depth-*.md`
WIKI_GLOB_IN_LOG = re.compile(r"`((?:wiki|roadmap)/[^`]*\*(?:\.md)?)`", re.IGNORECASE)

# ── 研究机构注册表（schema/institutions.json）──────────────────────────────
# 单一事实源：机构 id → {label, aliases}。节点「所属机构」默认从 frontmatter
# tags 里精确匹配 alias 派生（一个节点可属于多个机构）；页面可用 frontmatter
# `institutions: [..]` 显式覆盖。新增机构只需改 JSON，不必动前端。
INSTITUTIONS_REGISTRY_PATH = REPO_ROOT / "schema" / "institutions.json"


def _load_institution_registry(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    registry = data.get("registry", {})
    return registry if isinstance(registry, dict) else {}


def _build_institution_alias_map(registry: dict[str, dict[str, Any]]) -> dict[str, str]:
    """alias / canonical id（均小写）→ canonical id。"""
    alias_map: dict[str, str] = {}
    for canonical_id, meta in registry.items():
        alias_map[canonical_id.lower()] = canonical_id
        for alias in meta.get("aliases", []) or []:
            alias_map[str(alias).strip().lower()] = canonical_id
    return alias_map


INSTITUTION_REGISTRY: dict[str, dict[str, Any]] = _load_institution_registry(
    INSTITUTIONS_REGISTRY_PATH
)
INSTITUTION_ALIAS_MAP: dict[str, str] = _build_institution_alias_map(INSTITUTION_REGISTRY)
# 排除署名中的机构中英文名称（如 Physical Intelligence）。
INSTITUTION_NAMES = {
    name.casefold()
    for meta in INSTITUTION_REGISTRY.values()
    for name in str(meta["label"]).rstrip("）").split("（")
}

OTHER_COMMUNITY_ID = "community-other"
OTHER_COMMUNITY_LABEL = "其他（Other） 社区"

# ── 图谱主题注册表（schema/topics.json）────────────────────────────────────
# 站点所称「社区」即固定主题：节点主主题 → node.community，次主题 → node.community_secondary。
# 优先级：frontmatter `topic:` > seeds > tags 顺序匹配 > 邻居投票传播 > 其他。
TOPICS: list[dict[str, Any]] = load_topics()
TOPIC_BY_ID: dict[str, dict[str, Any]] = {str(t["id"]): t for t in TOPICS}
TOPIC_RANK: dict[str, int] = {str(t["id"]): idx for idx, t in enumerate(TOPICS)}
TOPIC_SEED_MAP: dict[str, str] = {
    str(seed): str(t["id"]) for t in TOPICS for seed in t.get("seeds", [])
}
TOPIC_TAG_MAP: dict[str, str] = {
    str(tag).lower(): str(t["id"]) for t in TOPICS for tag in t.get("tags", [])
}
# 每个节点最多两个主题（主 + 次）。
MAX_NODE_TOPICS = 2


def topic_community_id(topic_id: str) -> str:
    return f"community-{topic_id}"


def _community_label_map(community_meta: dict[str, dict[str, Any]]) -> dict[str, str]:
    return {str(cid): str(meta.get("label") or cid) for cid, meta in community_meta.items()}


def _community_label_for_node(
    base: dict[str, Any],
    community_labels: dict[str, str] | None,
) -> str:
    if not community_labels:
        return ""
    community_id = str(base.get("community") or "")
    if not community_id or community_id == OTHER_COMMUNITY_ID:
        return ""
    return community_labels.get(community_id, "")


# 社区展示名格式：「中文（English） 社区」。规范见 schema/naming.md § 图谱社区命名。
# 基名取 schema/topics.json 的 label，脚本再追加 ` 社区`；不符合时 generate 阶段打印 WARNING。
COMMUNITY_HUB_NAME_RE = re.compile(
    r"^[\u4e00-\u9fff]"  # 以中文开头
    r"[\u4e00-\u9fff\w\s·/·、，,\-：:]*"  # 中文主名（允许常见标点）
    r"（[^）]+）$"  # 全角括号内的英文/缩写副名
)
# 研究机构展示名与社区基名共用「中文（English）」格式（不含 ` 社区` 后缀）。规范见 schema/naming.md。
INSTITUTION_LABEL_RE = COMMUNITY_HUB_NAME_RE


def warn_nonconforming_institution_labels(
    registry: dict[str, dict[str, Any]] | None = None,
) -> None:
    """对未遵循「中文（English）」格式的机构 label 打印 WARNING（不阻塞生成）。"""
    if registry is None:
        registry = INSTITUTION_REGISTRY
    for inst_id, meta in registry.items():
        label = str((meta or {}).get("label", inst_id))
        if INSTITUTION_LABEL_RE.fullmatch(label):
            continue
        print(
            "WARNING: institution label does not match 中文（English） — "
            f"id={inst_id!r} label={label!r}; "
            "update schema/institutions.json (see schema/naming.md)"
        )


def warn_nonconforming_community_hub_names(
    community_meta: dict[str, dict[str, Any]],
) -> None:
    """对未遵循「中文（English）」格式的社区基名打印 WARNING（不阻塞生成）。"""
    for meta in community_meta.values():
        if meta["id"] == OTHER_COMMUNITY_ID:
            continue
        label = str(meta["label"])
        if not label.endswith(" 社区"):
            continue
        hub_name = label[: -len(" 社区")]
        if COMMUNITY_HUB_NAME_RE.fullmatch(hub_name):
            continue
        hub_id = meta.get("hub_id") or "?"
        print(
            "WARNING: community label does not match 中文（English） 社区 — "
            f"hub={hub_id!r} label={label!r}; "
            "fix label in schema/topics.json (see schema/naming.md)"
        )


COMMUNITY_WARNING_RATIO = 0.40
# V23: latest_wiki_nodes 默认/上限项数与回看窗口（天）。
LATEST_NODES_DEFAULT = 20
LATEST_NODES_CAP = 30
LATEST_NODES_WINDOW_DAYS = 30
LATEST_NODES_ENV_VAR = "GRAPH_LATEST_NODES_MAX"
# wiki-activity.json：按日导出全部节点（count 与 nodes 长度一致）。
# 更新记录页与热力图筛选依赖 git 活动时间线；单日条目过多时由前端折叠展示。


def wiki_recency_date(content: str, page: Path) -> date:
    """用于「最近更新」排序：取 frontmatter 的 updated / created 与文件 mtime 中的最大值。"""
    candidates: list[date] = []
    if content.startswith("---"):
        end = content.find("\n---", 3)
        if end != -1:
            fm = content[3:end]
            for key in ("updated", "created"):
                match = re.search(rf"^{key}\s*:\s*(\S+)", fm, re.MULTILINE)
                if not match:
                    continue
                raw = match.group(1).strip().strip("'\"")
                try:
                    candidates.append(date.fromisoformat(raw[:10]))
                except ValueError:
                    continue
    try:
        candidates.append(date.fromtimestamp(page.stat().st_mtime))
    except OSError:
        pass
    return max(candidates) if candidates else date.fromtimestamp(0)


def _wiki_node_detail_id(page_id: str) -> str:
    """将仓库内 .md 路径映射为站点页 id（与 scripts/utils/paths.path_to_id 一致）。"""
    return path_to_id(REPO_ROOT / page_id, REPO_ROOT)


def _normalize_wiki_rel_from_log_match(raw: str) -> str:
    s = raw.strip().strip("`'\"").rstrip("，。；、）)」』,.;:")
    if "*" in s:
        return s
    if not s.lower().endswith(".md"):
        s = s + ".md"
    return s


def _is_latest_node_path(rel: str) -> bool:
    """首页「最新知识节点」与活动时间线可收录的仓库相对路径（不含 README 与模块模板）。"""
    if "*" in rel or rel == "tech-map/modules/module-template.md":
        return False
    if rel == "README.md" or rel.endswith("/README.md"):
        return False
    return rel.startswith(("wiki/", "roadmap/", "references/", "tech-map/"))


def _expand_wiki_glob(pattern: str) -> list[str]:
    """将 log 中的 `wiki/.../*.md` / `roadmap/depth-*.md` 展开为仓库内存在的相对路径列表。"""
    rel = _normalize_wiki_rel_from_log_match(pattern)
    if "*" not in rel:
        return [rel] if (REPO_ROOT / rel).is_file() else []
    if not rel.lower().endswith(".md"):
        rel = rel + ".md"
    paths: list[str] = []
    for path in REPO_ROOT.glob(rel):
        if path.is_file():
            paths.append(str(path.relative_to(REPO_ROOT)).replace("\\", "/"))
    return sorted(paths)


def _health_fields(node: dict[str, Any]) -> dict[str, int]:
    """列表行（最新节点 / 更新记录 / 互链榜单）的健康度字段：得分 + 缺项位掩码。"""
    if node.get("health_score") is None:
        return {}
    return {
        "health_score": int(node["health_score"]),
        "health_gaps": int(node.get("health_gaps") or 0),
    }


def _append_latest_node(
    rel: str,
    *,
    node_by_id: dict[str, dict[str, Any]],
    seen: set[str],
    out: list[dict[str, Any]],
    log_date: str,
    first_log_dates: dict[str, str] | None = None,
    git_added_dates: dict[str, str] | None = None,
    community_labels: dict[str, str] | None = None,
    from_glob: bool = False,
    source: str = "log.md",
) -> None:
    if not _is_latest_node_path(rel) or rel in seen:
        return
    p = REPO_ROOT / rel
    if not p.is_file():
        return
    base = node_by_id.get(rel)
    if not base:
        return
    # 仅通配展开需要防幽灵：历史 structural 按「当前树」展开会把日后新建页
    # 灌进旧活动日。显式路径仍收录（测试假日志 / 特殊归因不受 git 钳制）。
    if from_glob and git_added_dates is not None:
        added_on = git_added_dates.get(rel)
        if added_on is not None and added_on > log_date:
            return
    seen.add(rel)
    entry: dict[str, Any] = {
        "path": rel,
        "detail_id": _wiki_node_detail_id(rel),
        "label": str(base.get("label") or Path(rel).stem),
        "type": str(base.get("type") or ""),
        "recency": log_date,
        "source": source,
    }
    if first_log_dates is not None:
        action = _wiki_node_action(rel, log_date, first_log_dates, git_added_dates)
        if action:
            entry["action"] = action
    has_repo = bool(base.get("has_repo") or base.get("_has_repo_source"))
    if not has_repo:
        try:
            has_repo = wiki_has_repo_source(p.read_text(encoding="utf-8"))
        except OSError:
            pass
    if has_repo:
        entry["has_repo"] = True
    community_label = _community_label_for_node(base, community_labels)
    if community_label:
        entry["community_label"] = community_label
    entry.update(_health_fields(base))
    out.append(entry)


def _log_sections(text: str) -> list[str]:
    """按 `## [` 切分 log.md，仅保留以日期标题开头的块，顺序为文件自上而下（新记录在上）。"""
    parts = re.split(r"(?=^## \[)", text, flags=re.MULTILINE)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if p.startswith("## ["):
            out.append(p)
    return out


def _log_section_op(chunk: str) -> str:
    """Parse op token from ``## [YYYY-MM-DD] <op> | ...``."""
    match = re.match(r"^## \[\d{4}-\d{2}-\d{2}\]\s+([^\s|]+)", chunk)
    return match.group(1).strip().lower() if match else ""


def _log_section_header_line(chunk: str) -> str:
    """Return the title line of a log section (first line only)."""
    return chunk.split("\n", 1)[0]


def _collect_wiki_paths_from_chunk(
    chunk: str,
    *,
    node_by_id: dict[str, dict[str, Any]],
    expand_globs: bool = True,
    text: str | None = None,
) -> list[str]:
    """从单条 log 块提取 wiki/roadmap 相对路径（块内去重、保序）。"""
    seen: set[str] = set()
    paths: list[str] = []
    source = text if text is not None else chunk

    def _maybe_add(rel: str) -> None:
        if not _is_latest_node_path(rel) or rel in seen:
            return
        if not (REPO_ROOT / rel).is_file() or rel not in node_by_id:
            return
        seen.add(rel)
        paths.append(rel)

    if expand_globs:
        for glob_match in WIKI_GLOB_IN_LOG.finditer(source):
            for rel in _expand_wiki_glob(glob_match.group(1)):
                _maybe_add(rel)
    for path_match in WIKI_PATH_IN_LOG.finditer(source):
        rel = _normalize_wiki_rel_from_log_match(path_match.group(0))
        if "*" in rel:
            if expand_globs:
                for expanded in _expand_wiki_glob(rel):
                    _maybe_add(expanded)
            continue
        _maybe_add(rel)
    return paths


def wiki_first_log_dates(nodes: list[dict[str, Any]]) -> dict[str, str]:
    """Map ``wiki/...md`` / ``roadmap/...md`` → 该路径在 ``log.md`` 中**首次被
    ingest/structural 显式引入**的日历日。

      仅扫描 ``ingest`` / ``structural`` 日志块；**从不展开** ``paper-*.md`` /
      ``depth-*.md`` 等 glob——历史 structural 常按当时语义写通配，若按「当前
      文件树」展开会把日后新建页误标成更早的首次出现日，进而在更新页把「新增」
      打成「维护」。批量建页应在日志里写明具体路径；未显式出现的节点回退到
      ``wiki_git_added_dates``。
    自最旧块向最新扫描。
    """
    if not LOG_MD_PATH.is_file():
        return {}
    sections = _log_sections(LOG_MD_PATH.read_text(encoding="utf-8"))
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    first_dates: dict[str, str] = {}
    for chunk in reversed(sections):
        date_m = re.match(r"^## \[(\d{4}-\d{2}-\d{2})\]", chunk)
        if not date_m:
            continue
        log_date = date_m.group(1)
        try:
            date.fromisoformat(log_date)
        except ValueError:
            continue
        op = _log_section_op(chunk)
        if op not in {"ingest", "structural"}:
            continue
        header = _log_section_header_line(chunk)
        body = chunk[len(header) :]
        for rel in _collect_wiki_paths_from_chunk(
            chunk,
            node_by_id=node_by_id,
            expand_globs=False,
            text=header,
        ):
            if rel not in first_dates:
                first_dates[rel] = log_date
        for rel in _collect_wiki_paths_from_chunk(
            chunk,
            node_by_id=node_by_id,
            expand_globs=False,
            text=body,
        ):
            if rel not in first_dates:
                first_dates[rel] = log_date
    return first_dates


def wiki_last_log_dates(nodes: list[dict[str, Any]]) -> dict[str, str]:
    """Map 图谱节点 id → 该节点在 ``log.md`` 中**最近一次出现**的日历日。

    与 ``wiki_activity_from_log``（「更新记录」页数据源）使用同一套路径解析与
    校验规则：全量 op、glob 展开、仅保留仓库现存且在图谱节点中的路径。
    log.md 新记录在上，自新向旧扫描，每个节点的首次命中即最近活跃日；
    从未在日志中出现的节点不收录（前端按「无更新日期」处理）。
    """
    if not LOG_MD_PATH.is_file():
        return {}
    sections = _log_sections(LOG_MD_PATH.read_text(encoding="utf-8"))
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    last_dates: dict[str, str] = {}
    for chunk in sections:
        date_m = re.match(r"^## \[(\d{4}-\d{2}-\d{2})\]", chunk)
        if not date_m:
            continue
        log_date = date_m.group(1)
        try:
            date.fromisoformat(log_date)
        except ValueError:
            continue
        for rel in _collect_wiki_paths_from_chunk(chunk, node_by_id=node_by_id, expand_globs=True):
            if rel not in last_dates:
                last_dates[rel] = log_date
    return last_dates


_GIT_LOG_BOUNDARY = "\x01"


@dataclass
class WikiGitHistory:
    """One pass over ``git log --name-status -- wiki roadmap``.

    ``git log`` is newest-first, so ``last_dates`` keeps the first sighting and
    ``added_dates`` is overwritten until the oldest ``A`` remains.
    """

    added_dates: dict[str, str] = field(default_factory=dict)
    last_dates: dict[str, str] = field(default_factory=dict)
    touches_by_date: dict[str, list[str]] = field(default_factory=dict)


_WIKI_GIT_ADDED_DATES_CACHE: dict[str, str] | None = None
_WIKI_GIT_HISTORY_CACHE: WikiGitHistory | None = None


def _iter_wiki_md_paths() -> list[str]:
    return sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in _iter_graph_pages())


def _git_is_shallow() -> bool:
    """True when the repo is a shallow clone (e.g. Actions ``fetch-depth: 1``)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0 and result.stdout.strip().lower() == "true"


def _empty_wiki_git_history() -> WikiGitHistory:
    return WikiGitHistory()


def _parse_wiki_git_name_status(log_text: str, current_paths: list[str]) -> WikiGitHistory:
    """Parse ``git log --name-status`` output into added / last-touch / daily paths."""
    alias = {p: p for p in current_paths}
    added_date: dict[str, str] = {}
    last_dates: dict[str, str] = {}
    touches_by_date: dict[str, list[str]] = {}
    day_seen: dict[str, set[str]] = defaultdict(set)
    date_str: str | None = None

    def record_touch(cur: str, day: str) -> None:
        if cur not in last_dates:
            last_dates[cur] = day
        if cur not in day_seen[day]:
            day_seen[day].add(cur)
            touches_by_date.setdefault(day, []).append(cur)

    for line in log_text.splitlines():
        if line.startswith(_GIT_LOG_BOUNDARY):
            date_str = line[1:].strip() or None
            continue
        if not date_str or "\t" not in line:
            continue
        parts = line.split("\t")
        status = parts[0]
        if not status:
            continue
        kind = status[0]

        if kind in ("R", "C") and len(parts) >= 3:
            old, new = parts[1], parts[2]
            cur = alias.get(new)
            if cur is None:
                continue
            record_touch(cur, date_str)
            if kind == "R":
                if new != old:
                    del alias[new]
                alias[old] = cur
            else:
                added_date[cur] = date_str
                del alias[new]
        elif len(parts) >= 2:
            path = parts[1]
            cur = alias.get(path)
            if cur is None:
                continue
            if kind == "D":
                del alias[path]
                continue
            if kind in ("A", "M", "T"):
                record_touch(cur, date_str)
            if kind == "A":
                added_date[cur] = date_str

    return WikiGitHistory(
        added_dates=added_date,
        last_dates=last_dates,
        touches_by_date=touches_by_date,
    )


def collect_wiki_git_history(*, force_refresh: bool = False) -> WikiGitHistory:
    """Scan git history once for wiki/roadmap add dates, last touch, and daily touches.

    浅克隆下 tip 会把几乎所有文件标成 ``A``（同一天），不可信 → 返回空历史，
    调用方回退 ``log.md``。部署侧须 ``fetch-depth: 0``。
    """
    global _WIKI_GIT_HISTORY_CACHE, _WIKI_GIT_ADDED_DATES_CACHE
    if not force_refresh and _WIKI_GIT_HISTORY_CACHE is not None:
        return _WIKI_GIT_HISTORY_CACHE

    if _git_is_shallow():
        print(
            "⚠️  shallow git clone detected; skip wiki git activity "
            "(would mark nearly all files as added on tip day). "
            "Use actions/checkout fetch-depth: 0.",
            flush=True,
        )
        empty = _empty_wiki_git_history()
        _WIKI_GIT_HISTORY_CACHE = empty
        _WIKI_GIT_ADDED_DATES_CACHE = {}
        return empty

    current_paths = _iter_wiki_md_paths()
    if not current_paths:
        empty = _empty_wiki_git_history()
        _WIKI_GIT_HISTORY_CACHE = empty
        _WIKI_GIT_ADDED_DATES_CACHE = {}
        return empty

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "-c",
                "core.quotepath=false",
                "log",
                "--topo-order",
                "--no-merges",
                f"--format={_GIT_LOG_BOUNDARY}%cs",
                "--name-status",
                "--",
                "wiki",
                "roadmap",
                "references",
                "tech-map",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if result.returncode != 0:
            empty = _empty_wiki_git_history()
            _WIKI_GIT_HISTORY_CACHE = empty
            _WIKI_GIT_ADDED_DATES_CACHE = {}
            return empty
    except (subprocess.SubprocessError, OSError):
        empty = _empty_wiki_git_history()
        _WIKI_GIT_HISTORY_CACHE = empty
        _WIKI_GIT_ADDED_DATES_CACHE = {}
        return empty

    history = _parse_wiki_git_name_status(result.stdout, current_paths)
    _WIKI_GIT_HISTORY_CACHE = history
    _WIKI_GIT_ADDED_DATES_CACHE = history.added_dates
    return history


def wiki_git_added_dates(*, force_refresh: bool = False) -> dict[str, str]:
    """Map ``wiki/...md`` / ``roadmap/...md`` → ISO committer date of first git add.

    新增/维护徽章的**新建日**以本表为准（完整 git 历史）。浅克隆返回空 dict，
    调用方回退 ``wiki_first_log_dates``。
    """
    return collect_wiki_git_history(force_refresh=force_refresh).added_dates


def _wiki_node_action(
    rel: str,
    log_date: str,
    first_log_dates: dict[str, str],
    git_added_dates: dict[str, str] | None = None,
) -> str | None:
    """Classify a calendar-day wiki touch as ``added`` or ``maintained``.

    新建日与活动日同一天 → ``added``，否则 ``maintained``。
    **新建日完全以 git 首次加入日为准**；仅当 git 不可用时回退 log.md
    ingest/structural 首日。
    """
    git_day = git_added_dates.get(rel) if git_added_dates else None
    first_day = git_day if git_day is not None else first_log_dates.get(rel)
    if not first_day:
        return None
    return "added" if first_day == log_date else "maintained"


def latest_wiki_nodes_from_log(
    nodes: list[dict[str, Any]],
    *,
    max_items: int = LATEST_NODES_DEFAULT,
    window_days: int = LATEST_NODES_WINDOW_DAYS,
    community_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """log.md 回退：解析最近窗口内日志出现的 wiki / roadmap 节点（浅克隆时使用）。"""
    if max_items <= 0:
        return []
    if not LOG_MD_PATH.is_file():
        return []
    text = LOG_MD_PATH.read_text(encoding="utf-8")
    sections = _log_sections(text)
    if not sections:
        return []
    first_m = re.match(r"^## \[(\d{4}-\d{2}-\d{2})\]", sections[0])
    if not first_m:
        return []
    try:
        target_date = date.fromisoformat(first_m.group(1))
    except ValueError:
        return []
    cutoff_date = target_date - timedelta(days=max(window_days - 1, 0))
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    first_log_dates = wiki_first_log_dates(nodes)
    git_added_dates = wiki_git_added_dates()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    for chunk in sections:
        if len(out) >= max_items:
            break
        date_m = re.match(r"^## \[(\d{4}-\d{2}-\d{2})\]", chunk)
        if not date_m:
            continue
        try:
            chunk_date = date.fromisoformat(date_m.group(1))
        except ValueError:
            continue
        if chunk_date < cutoff_date:
            break
        log_date = date_m.group(1)
        for m in WIKI_GLOB_IN_LOG.finditer(chunk):
            for rel in _expand_wiki_glob(m.group(1)):
                _append_latest_node(
                    rel,
                    node_by_id=node_by_id,
                    seen=seen,
                    out=out,
                    log_date=log_date,
                    first_log_dates=first_log_dates,
                    git_added_dates=git_added_dates,
                    community_labels=community_labels,
                    from_glob=True,
                )
        for m in WIKI_PATH_IN_LOG.finditer(chunk):
            rel = _normalize_wiki_rel_from_log_match(m.group(0))
            if "*" in rel:
                for expanded in _expand_wiki_glob(rel):
                    _append_latest_node(
                        expanded,
                        node_by_id=node_by_id,
                        seen=seen,
                        out=out,
                        log_date=log_date,
                        first_log_dates=first_log_dates,
                        git_added_dates=git_added_dates,
                        community_labels=community_labels,
                        from_glob=True,
                    )
                continue
            _append_latest_node(
                rel,
                node_by_id=node_by_id,
                seen=seen,
                out=out,
                log_date=log_date,
                first_log_dates=first_log_dates,
                git_added_dates=git_added_dates,
                community_labels=community_labels,
            )
    return out[:max_items]


def wiki_activity_from_log(
    nodes: list[dict[str, Any]],
    *,
    community_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """log.md 回退：全量日志按日汇总 wiki/roadmap 节点（浅克隆时使用）。"""
    if not LOG_MD_PATH.is_file():
        return []
    sections = _log_sections(LOG_MD_PATH.read_text(encoding="utf-8"))
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    first_log_dates = wiki_first_log_dates(nodes)
    git_added_dates = wiki_git_added_dates()
    seen_by_date: dict[str, set[str]] = {}
    metas_by_date: dict[str, list[dict[str, Any]]] = {}

    for chunk in sections:
        date_m = re.match(r"^## \[(\d{4}-\d{2}-\d{2})\]", chunk)
        if not date_m:
            continue
        log_date = date_m.group(1)
        try:
            date.fromisoformat(log_date)
        except ValueError:
            continue
        seen = seen_by_date.setdefault(log_date, set())
        day_out = metas_by_date.setdefault(log_date, [])
        for m in WIKI_GLOB_IN_LOG.finditer(chunk):
            for rel in _expand_wiki_glob(m.group(1)):
                _append_latest_node(
                    rel,
                    node_by_id=node_by_id,
                    seen=seen,
                    out=day_out,
                    log_date=log_date,
                    first_log_dates=first_log_dates,
                    git_added_dates=git_added_dates,
                    community_labels=community_labels,
                    from_glob=True,
                )
        for m in WIKI_PATH_IN_LOG.finditer(chunk):
            rel = _normalize_wiki_rel_from_log_match(m.group(0))
            if "*" in rel:
                for expanded in _expand_wiki_glob(rel):
                    _append_latest_node(
                        expanded,
                        node_by_id=node_by_id,
                        seen=seen,
                        out=day_out,
                        log_date=log_date,
                        first_log_dates=first_log_dates,
                        git_added_dates=git_added_dates,
                        community_labels=community_labels,
                        from_glob=True,
                    )
                continue
            _append_latest_node(
                rel,
                node_by_id=node_by_id,
                seen=seen,
                out=day_out,
                log_date=log_date,
                first_log_dates=first_log_dates,
                git_added_dates=git_added_dates,
                community_labels=community_labels,
            )

    return _pack_activity_days(metas_by_date)


def _pack_activity_days(metas_by_date: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """将按日聚合的节点元数据打包成 wiki-activity.json 的 days 数组。"""
    days: list[dict[str, Any]] = []
    for log_date in sorted(metas_by_date):
        metas = metas_by_date[log_date]
        if not metas:
            continue
        nodes_out: list[dict[str, Any]] = []
        added_count = 0
        maintained_count = 0
        for meta in metas:
            node_entry: dict[str, Any] = {
                "detail_id": meta["detail_id"],
                "label": meta["label"],
                "type": meta["type"],
            }
            if meta.get("path"):
                node_entry["path"] = meta["path"]
            action = meta.get("action")
            if action:
                node_entry["action"] = action
                if action == "added":
                    added_count += 1
                else:
                    maintained_count += 1
            if meta.get("has_repo"):
                node_entry["has_repo"] = True
            community_label = meta.get("community_label")
            if community_label:
                node_entry["community_label"] = community_label
            node_entry.update(_health_fields(meta))
            nodes_out.append(node_entry)
        day_entry: dict[str, Any] = {
            "date": log_date,
            "count": len(metas),
            "nodes": nodes_out,
        }
        if added_count:
            day_entry["added_count"] = added_count
        if maintained_count:
            day_entry["maintained_count"] = maintained_count
        days.append(day_entry)
    return days


def wiki_activity_from_git(
    nodes: list[dict[str, Any]],
    *,
    community_labels: dict[str, str] | None = None,
    history: WikiGitHistory | None = None,
) -> list[dict[str, Any]]:
    """从 git 历史汇总每日 wiki/roadmap 触达（首页热力图 / 更新记录）。"""
    hist = history if history is not None else collect_wiki_git_history()
    if not hist.touches_by_date:
        return []
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    first_log_dates: dict[str, str] = {}
    git_added_dates = hist.added_dates
    seen_by_date: dict[str, set[str]] = {}
    metas_by_date: dict[str, list[dict[str, Any]]] = {}
    for log_date, paths in hist.touches_by_date.items():
        seen = seen_by_date.setdefault(log_date, set())
        day_out = metas_by_date.setdefault(log_date, [])
        for rel in paths:
            _append_latest_node(
                rel,
                node_by_id=node_by_id,
                seen=seen,
                out=day_out,
                log_date=log_date,
                first_log_dates=first_log_dates,
                git_added_dates=git_added_dates,
                community_labels=community_labels,
                source="git",
            )
    return _pack_activity_days(metas_by_date)


def wiki_activity(
    nodes: list[dict[str, Any]],
    *,
    community_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """站点活动时间线：优先 git，浅克隆或 git 失败时回退 log.md。"""
    git_days = wiki_activity_from_git(nodes, community_labels=community_labels)
    if git_days:
        return git_days
    return wiki_activity_from_log(nodes, community_labels=community_labels)


def latest_wiki_nodes_from_git(
    nodes: list[dict[str, Any]],
    *,
    max_items: int = LATEST_NODES_DEFAULT,
    window_days: int = LATEST_NODES_WINDOW_DAYS,
    community_labels: dict[str, str] | None = None,
    history: WikiGitHistory | None = None,
) -> list[dict[str, Any]]:
    """首页「最新知识节点」：最近窗口内 git **新增**（首次加入日）的 wiki/roadmap 页。

    以最近一次出现 ``A`` 的日历日为窗口右缘，只收录 ``action=added``，
    同日顺序为 git log 新→旧（先看到的路径优先）。
    """
    if max_items <= 0:
        return []
    hist = history if history is not None else collect_wiki_git_history()
    if not hist.touches_by_date:
        return []
    added_by_date: list[tuple[str, list[str]]] = []
    for day, paths in hist.touches_by_date.items():
        added_paths = [p for p in paths if hist.added_dates.get(p) == day]
        if added_paths:
            added_by_date.append((day, added_paths))
    if not added_by_date:
        return []
    added_by_date.sort(key=lambda item: item[0], reverse=True)
    try:
        target_date = date.fromisoformat(added_by_date[0][0])
    except ValueError:
        return []
    cutoff_date = target_date - timedelta(days=max(window_days - 1, 0))
    node_by_id: dict[str, dict[str, Any]] = {str(n["id"]): n for n in nodes}
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    first_log_dates: dict[str, str] = {}
    for log_date, paths in added_by_date:
        if len(out) >= max_items:
            break
        try:
            chunk_date = date.fromisoformat(log_date)
        except ValueError:
            continue
        if chunk_date < cutoff_date:
            break
        for rel in paths:
            _append_latest_node(
                rel,
                node_by_id=node_by_id,
                seen=seen,
                out=out,
                log_date=log_date,
                first_log_dates=first_log_dates,
                git_added_dates=hist.added_dates,
                community_labels=community_labels,
                source="git",
            )
            if len(out) >= max_items:
                break
    return out[:max_items]


def resolve_latest_wiki_nodes(
    nodes: list[dict[str, Any]],
    *,
    max_items: int = LATEST_NODES_DEFAULT,
    window_days: int = LATEST_NODES_WINDOW_DAYS,
    community_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """首页最新节点：优先 git 新增；git 不可用时回退 log.md。"""
    history = collect_wiki_git_history()
    if history.touches_by_date:
        return latest_wiki_nodes_from_git(
            nodes,
            max_items=max_items,
            window_days=window_days,
            community_labels=community_labels,
            history=history,
        )
    return latest_wiki_nodes_from_log(
        nodes,
        max_items=max_items,
        window_days=window_days,
        community_labels=community_labels,
    )


def wiki_last_activity_dates(nodes: list[dict[str, Any]]) -> dict[str, str]:
    """图谱「更新明度」时间口径：优先 git 最近触达日，否则 log.md。"""
    history = collect_wiki_git_history()
    if history.last_dates:
        node_ids = {str(n["id"]) for n in nodes}
        return {path: day for path, day in history.last_dates.items() if path in node_ids}
    return wiki_last_log_dates(nodes)


def wiki_added_dates(nodes: list[dict[str, Any]]) -> dict[str, str]:
    """图谱「新增」日：优先 git 首次加入日（A），否则 log.md 首次显式出现。"""
    history = collect_wiki_git_history()
    node_ids = {str(n["id"]) for n in nodes}
    if history.added_dates:
        return {path: day for path, day in history.added_dates.items() if path in node_ids}
    return {path: day for path, day in wiki_first_log_dates(nodes).items() if path in node_ids}


def resolve_latest_nodes_max(cli_value: int | None) -> int:
    """统一解析 latest_wiki_nodes 上限：CLI > 环境变量 > 默认值，并 clamp 到 [1, CAP]。"""
    candidate: int | None = cli_value
    if candidate is None:
        raw = os.environ.get(LATEST_NODES_ENV_VAR, "").strip()
        if raw:
            try:
                candidate = int(raw)
            except ValueError:
                candidate = None
    if candidate is None:
        return LATEST_NODES_DEFAULT
    return max(1, min(candidate, LATEST_NODES_CAP))


def wiki_has_repo_source(content: str) -> bool:
    """Wiki 页是否有开源代码（判据见 ``export_minimal.page_has_repo_source``）。"""
    return page_has_repo_source(content)


# ingest 未完成的 frontmatter status → 健康度上限（取值 stub | draft | complete，见 schema/page-types.md）。
# complete 与缺省不封顶。
HEALTH_STATUS_CAPS = {"stub": 1, "draft": 2}

# 健康度缺项位掩码（health_gaps，供浮窗 / 侧栏 / 列表行提示「缺什么」）：第 i 位 = 第 i 个得分项未拿到，
# 位 8 = status 为 stub/draft（与 report_health.py 的「status 未 complete」同口径）。
# wiki 页三项：元数据 / 阅读骨架 / 原文通读；roadmap 页三项：首屏导读 / 站内链接 / 阶段化结构。
# references/ 索引页三项：摘要与来源 / 选读导航 / 分类覆盖与交叉链接（不假定单篇原文通读）。
# tech-map/ 技术地图节点三项：摘要与来源 / 结构图谱与导航 / 站内入口 ≥3。
HEALTH_GAP_STATUS = 8


# 统一阅读骨架（page-types.md「新增页面最低质量标准」9 项），每项为 ``## `` 标题关键词；
# 同义标题按 lint_wiki 口径放行（如论文页「核心机制」「局限与工程实践」）。
# query 页走自身结构，只要求 scaffold_wiki_page.self_check 的公共三项。
HEALTH_SKELETON_SECTIONS = (
    ("一句话定义",),
    ("英文缩写速查",),
    ("为什么重要",),
    ("核心原理", "核心机制", "方法栈", "流程总览"),
    ("工程实践",),
    ("局限",),
    ("关联",),
    ("参考来源",),
    ("继续阅读",),
)
HEALTH_QUERY_SECTIONS = (("英文缩写速查",), ("关联",), ("参考来源",))


def has_reading_skeleton(content: str, page_type: str) -> bool:
    """页面是否覆盖统一阅读骨架的全部小节。"""
    sections = HEALTH_QUERY_SECTIONS if page_type == "query" else HEALTH_SKELETON_SECTIONS
    return all(has_section(content, list(keywords)) for keywords in sections)


def compute_health(content: str, page: Path) -> tuple[int, int]:
    """计算节点健康度（0-3）与缺项位掩码，与 ingest 完成度挂钩，三项均可自动检查：

    +1: 元数据：有 summary frontmatter，且有 frontmatter sources 或正文参考来源区块（缺则置位 1）
    +1: 阅读骨架达标：``has_reading_skeleton``（page-types.md 最低质量标准；缺则置位 2）
    +1: 原文已读完：``original_fully_read``（frontmatter original 指向的归档均标「通读：已完成」；缺则置位 4）

    再按 frontmatter status 封顶（``HEALTH_STATUS_CAPS``）：stub ≤1，draft ≤2（置位 ``HEALTH_GAP_STATUS``）。
    无 frontmatter 时三项均不计分。
    """
    if not content.startswith("---"):
        return 0, 7
    end = content.find("\n---", 3)
    if end == -1:
        return 0, 7
    fm = content[3:end]
    body = content[end + 4 :]
    sources_match = re.search(r"^sources\s*:(.*?)(?=^\w|\Z)", fm, re.MULTILINE | re.DOTALL)
    has_sources = (sources_match and sources_match.group(1).strip()) or "## 参考来源" in body
    checks = (
        bool(re.search(r"^summary\s*:", fm, re.MULTILINE) and has_sources),
        has_reading_skeleton(content, parse_frontmatter_type(content)),
        original_fully_read(content, page, SOURCES_DIR),
    )
    score = sum(checks)
    gaps = sum(1 << i for i, ok in enumerate(checks) if not ok)
    status_match = re.search(r"^status\s*:\s*(\S+)", fm, re.MULTILINE)
    if status_match:
        cap = HEALTH_STATUS_CAPS.get(status_match.group(1).strip("'\"").lower())
        if cap is not None:
            score = min(score, cap)
            gaps |= HEALTH_GAP_STATUS
    return score, gaps


def compute_health_score(content: str, page: Path) -> int:
    """节点健康度（0-3），判据见 ``compute_health``。"""
    return compute_health(content, page)[0]


# roadmap/ 路线页站内链接达到该阈值视为「已接入交叉引用网络」
ROADMAP_HEALTH_MIN_INTERNAL_LINKS = 5
# tech-map/ 技术地图节点站内链接达到该阈值视为「已接入站内知识入口」
TECH_MAP_HEALTH_MIN_INTERNAL_LINKS = 3


def compute_tech_map_health(content: str, internal_link_count: int) -> tuple[int, int]:
    """技术地图节点健康度（0–3）：不套用论文精读「原文通读」规则。

    +1: frontmatter 摘要 + 实际来源（sources 或「参考来源」节）
    +1: 结构图谱与导航（至少 3 个二级小节且含 Mermaid 图）
    +1: 站内知识入口（至少 3 条站内链接）

    位掩码与其他页面保持一致；stub/draft 按 status 封顶。
    """
    fm, body = parse_raw_frontmatter(content)
    if not fm:
        return 0, 7
    has_sources = bool(
        parse_frontmatter_list(content, "sources")
        or re.search(r"^##\s+参考来源", body, re.MULTILINE)
    )
    has_structure = "```mermaid" in body and len(re.findall(r"^##\s+\S", body, re.MULTILINE)) >= 3
    checks = (
        bool(re.search(r"^summary\s*:\s*\S", fm, re.MULTILINE) and has_sources),
        has_structure,
        internal_link_count >= TECH_MAP_HEALTH_MIN_INTERNAL_LINKS,
    )
    score = sum(checks)
    gaps = sum(1 << i for i, ok in enumerate(checks) if not ok)
    status_match = re.search(r"^status\s*:\s*(\S+)", fm, re.MULTILINE)
    if status_match:
        cap = HEALTH_STATUS_CAPS.get(status_match.group(1).strip("'\"").lower())
        if cap is not None:
            score = min(score, cap)
            gaps |= HEALTH_GAP_STATUS
    return score, gaps


def compute_reference_health(content: str, internal_link_count: int) -> tuple[int, int]:
    """参考索引页健康度（0–3）：不套用单篇 wiki 原文通读规则。

    +1: frontmatter 摘要 + 实际来源（sources 或「参考来源」节）
    +1: 问题导向导航标题 + 可选择的表格或 Mermaid 图
    +1: 至少 3 个分类小节 + 5 条站内链接

    位掩码与其他页面保持一致；不根据 status/日期/字符串标签硬设满分。
    """
    fm, body = parse_raw_frontmatter(content)
    if not fm:
        return 0, 7
    has_sources = bool(
        parse_frontmatter_list(content, "sources")
        or re.search(r"^##\s+参考来源", body, re.MULTILINE)
    )
    guide_heading = re.search(r"^##\s+(?:按问题找|选读|快速入口|阅读路径)", body, re.MULTILINE)
    guide_table = re.search(r"^\|[^|\n]+\|", body, re.MULTILINE)
    has_guide = bool(guide_heading and (guide_table or "```mermaid" in body))
    has_categories = (
        len(re.findall(r"^###\s+\S", body, re.MULTILINE)) >= 3 and internal_link_count >= 5
    )
    checks = (
        bool(re.search(r"^summary\s*:\s*\S", fm, re.MULTILINE) and has_sources),
        has_guide,
        has_categories,
    )
    score = sum(checks)
    gaps = sum(1 << i for i, ok in enumerate(checks) if not ok)
    status_match = re.search(r"^status\s*:\s*(\S+)", fm, re.MULTILINE)
    if status_match:
        cap = HEALTH_STATUS_CAPS.get(status_match.group(1).strip("'\"").lower())
        if cap is not None:
            score = min(score, cap)
            gaps |= HEALTH_GAP_STATUS
    return score, gaps


def compute_roadmap_health(content: str, internal_link_count: int) -> tuple[int, int]:
    """计算 roadmap/ 路线页健康度（0-3）与缺项位掩码。

    路线页按仓库约定不带 frontmatter（见 lint_wiki 的豁免目录），
    frontmatter 规则会恒判 0 分，故改用正文自身的质量信号：

    +1: 首屏有 **摘要** / **首屏导读** 导读行（缺则置位 1）
    +1: 站内链接数达到阈值（已接入 wiki 交叉引用网络；缺则置位 2）
    +1: 有阶段化结构标题（纵深页 ``## Stage N`` / 主路线 ``## L−1``…``## L7``；缺则置位 4）
    """
    checks = (
        bool(re.search(r"^\*\*(摘要|首屏导读)\*\*", content, re.MULTILINE)),
        internal_link_count >= ROADMAP_HEALTH_MIN_INTERNAL_LINKS,
        bool(re.search(r"^##+\s*(?:Stage\s|L[−-]?\d)", content, re.MULTILINE)),
    )
    return sum(checks), sum(1 << i for i, ok in enumerate(checks) if not ok)


def compute_roadmap_health_score(content: str, internal_link_count: int) -> int:
    """roadmap/ 路线页健康度（0-3），判据见 ``compute_roadmap_health``。"""
    return compute_roadmap_health(content, internal_link_count)[0]


def parse_frontmatter_type(content: str) -> str:
    fm, _ = parse_raw_frontmatter(content)
    if not fm:
        return ""
    for line in fm.splitlines():
        if line.strip().startswith("type:"):
            return line.split(":", 1)[1].strip().strip("'\"")
    return ""


def extract_title(content: str) -> str:
    match = re.search(r"^# (.+)", content, re.MULTILINE)
    if not match:
        return ""
    # 图谱节点 label 不经 Markdown 渲染；还原 H1 转义（如 A\* → A*）
    title = match.group(1).strip()
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", title)


def parse_frontmatter_topics(content: str) -> list[str]:
    """frontmatter 显式主题 `topic:`（标量 `topic: vla` 或列表 `topic: [vla, manipulation]`），小写去重保序。"""
    items = parse_frontmatter_list(content, "topic")
    if not items:
        fm, _ = parse_raw_frontmatter(content)
        if fm:
            scalar = re.search(r"^topic\s*:\s*([^\s\[#][^#\n]*)", fm, re.MULTILINE)
            if scalar:
                items = [scalar.group(1)]
    out: list[str] = []
    for item in items:
        topic_id = item.strip().strip("'\"").lower()
        if topic_id and topic_id not in out:
            out.append(topic_id)
    return out


def derive_node_institutions(content: str, alias_map: dict[str, str] | None = None) -> list[str]:
    """节点「所属机构」（canonical id，去重保序，可多归属）。

    frontmatter 显式 `institutions:` 非空时以其为准（覆盖）；否则从 `tags:` 派生。
    两种来源都经 alias_map 归一到 canonical id，非机构 token 丢弃。
    """
    if alias_map is None:
        alias_map = INSTITUTION_ALIAS_MAP
    explicit = parse_frontmatter_list(content, "institutions")
    source = explicit if explicit else parse_frontmatter_list(content, "tags")
    out: list[str] = []
    seen: set[str] = set()
    for token in source:
        canonical = alias_map.get(str(token).strip().lower())
        if canonical and canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def build_institutions_summary(
    nodes: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """汇总各机构命中节点数：[{id, label, size}]，按 size 降序、label 升序。"""
    if registry is None:
        registry = INSTITUTION_REGISTRY
    counts: Counter[str] = Counter()
    for node in nodes:
        for inst_id in node.get("institutions", []) or []:
            counts[inst_id] += 1
    summary = [
        {
            "id": inst_id,
            "label": (registry.get(inst_id) or {}).get("label", inst_id),
            "size": size,
        }
        for inst_id, size in counts.items()
    ]
    summary.sort(key=lambda item: (-int(item["size"]), str(item["label"])))
    return summary


def extract_internal_links(content: str, source_path: Path) -> list[Path]:
    """提取页面中所有指向 wiki/ 或 roadmap/ 的相对链接。
    支持：
    1. 标准 Markdown: [label](path.md)
    2. Frontmatter related: - path.md
    3. Wikilinks: [[name]]
    """
    targets = []

    graph_dirs = _active_graph_dirs()

    def is_graph_path(p: Path) -> bool:
        if not p.exists():
            return False
        for root in graph_dirs:
            try:
                p.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    # 1. 标准 Markdown 链接（先去代码块，支持 .md#anchor 锚点链接）
    for href in _extract_md_links(content):
        if not href.endswith(".md"):
            continue
        resolved = (source_path.parent / href).resolve()
        if is_graph_path(resolved):
            targets.append(resolved)

    # 2. Frontmatter 'related' 列表
    fm, _ = parse_raw_frontmatter(content)
    if fm:
        related_match = re.search(r"^related\s*:(.*?)(?=^\w|\Z)", fm, re.MULTILINE | re.DOTALL)
        if related_match:
            for line in related_match.group(1).splitlines():
                line = line.strip().strip("- ")
                if line.endswith(".md"):
                    resolved = (source_path.parent / line).resolve()
                    if is_graph_path(resolved):
                        targets.append(resolved)

    # 3. Wikilinks [[name]]
    stem_map = wiki_stem_to_path()
    for match in re.finditer(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", content):
        stem = match.group(1).strip()
        if stem in stem_map:
            targets.append(stem_map[stem])

    return sorted(set(targets), key=lambda path: str(path.relative_to(REPO_ROOT)))


def extract_route_order(content: str, source_path: Path) -> list[str]:
    """路线起点 + 正文内链首次提及顺序；不使用按字母排序的图谱邻接表。"""
    body = strip_frontmatter(content)
    # Markdown token 顺序即读者提及顺序，天然跳过代码、注释并支持引用式链接。
    tokens = MarkdownIt("commonmark").enable("table").parse(body)
    hrefs = [
        str(child.attrGet("href") or "")
        for token in tokens
        for child in token.children or []
        if child.type == "link_open"
    ]
    hub_id = str(source_path.relative_to(REPO_ROOT))
    order = [hub_id]
    seen = {hub_id}
    for href in hrefs:
        url = urlsplit(href)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (source_path.parent / unquote(url.path)).resolve()
        if not target.is_file() or target.suffix != ".md":
            continue
        if not any(target.is_relative_to(root) for root in _active_graph_dirs()):
            continue
        target_id = str(target.relative_to(REPO_ROOT))
        if target_id not in seen:
            order.append(target_id)
            seen.add(target_id)
    return order


def build_undirected_adjacency(
    node_ids: list[str], edges: list[dict[str, str]]
) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        adjacency[source].add(target)
        adjacency[target].add(source)
    return adjacency


def derive_node_topics(
    node_id: str,
    explicit: list[str],
    tags: list[str],
) -> tuple[list[str], str]:
    """节点主题（≤2，主在前）及来源：explicit / seed / tags；无命中返回 ([], "")。

    frontmatter `topic:` 非空且合法时整体覆盖；否则种子页主题居首，再按 tags 书写顺序
    追加不同主题。非法 topic id 在此忽略，由 lint 报出。
    """
    valid_explicit = [tid for tid in explicit if tid in TOPIC_BY_ID]
    if valid_explicit:
        return valid_explicit[:MAX_NODE_TOPICS], "explicit"
    ordered: list[str] = []
    seed_topic = TOPIC_SEED_MAP.get(node_id)
    if seed_topic:
        ordered.append(seed_topic)
    for tag in tags:
        topic_id = TOPIC_TAG_MAP.get(str(tag).lower())
        if topic_id and topic_id not in ordered:
            ordered.append(topic_id)
    if not ordered:
        return [], ""
    return ordered[:MAX_NODE_TOPICS], ("seed" if seed_topic else "tags")


def propagate_topics(
    assigned: dict[str, str],
    adjacency: dict[str, set[str]],
) -> dict[str, str]:
    """未定主题的节点按已定主题邻居投票（同步逐轮，平票取注册表靠前者），直到无新增。

    返回新增的 node → 主主题；与已定主题节点不连通的节点不出现在结果中。
    """
    known = dict(assigned)
    added: dict[str, str] = {}
    while True:
        round_new: dict[str, str] = {}
        for node in sorted(adjacency):
            if node in known:
                continue
            votes = Counter(known[nb] for nb in adjacency[node] if nb in known)
            if votes:
                round_new[node] = min(votes, key=lambda tid: (-votes[tid], TOPIC_RANK[tid]))
        if not round_new:
            return added
        known.update(round_new)
        added.update(round_new)


def assign_communities(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """按 schema/topics.json 为节点定主题（社区）；返回 (社区列表, 社区元数据)。

    写入 node["community"]（主主题）、node["community_secondary"]（次主题，可缺省）
    与私有 node["_topic_source"]（explicit / seed / tags / propagated / other，写出前剔除）。
    """
    adjacency = build_undirected_adjacency([node["id"] for node in nodes], edges)
    topics_by_node: dict[str, list[str]] = {}
    for node in nodes:
        topics, source = derive_node_topics(
            str(node["id"]), node.get("_topics") or [], node.get("_tags") or []
        )
        if topics:
            topics_by_node[node["id"]] = topics
            node["_topic_source"] = source
    propagated = propagate_topics(
        {node_id: topics[0] for node_id, topics in topics_by_node.items()}, adjacency
    )

    sizes: Counter[str] = Counter()
    for node in nodes:
        node.pop("community_secondary", None)
        node_topics = topics_by_node.get(node["id"])
        if node_topics:
            node["community"] = topic_community_id(node_topics[0])
            if len(node_topics) > 1:
                node["community_secondary"] = topic_community_id(node_topics[1])
        elif node["id"] in propagated:
            node["community"] = topic_community_id(propagated[node["id"]])
            node["_topic_source"] = "propagated"
        else:
            node["community"] = OTHER_COMMUNITY_ID
            node["_topic_source"] = "other"
        sizes[node["community"]] += 1

    community_meta: dict[str, dict[str, Any]] = {}
    for topic in TOPICS:
        community_id = topic_community_id(str(topic["id"]))
        if not sizes.get(community_id):
            continue
        community_meta[community_id] = {
            "id": community_id,
            "label": f"{topic['label']} 社区",
            "size": sizes[community_id],
            "hub_id": topic["seeds"][0] if topic.get("seeds") else None,
        }
    community_meta[OTHER_COMMUNITY_ID] = {
        "id": OTHER_COMMUNITY_ID,
        "label": OTHER_COMMUNITY_LABEL,
        "size": sizes.get(OTHER_COMMUNITY_ID, 0),
        "hub_id": None,
    }

    community_list = sorted(
        community_meta.values(),
        key=lambda item: (
            item["id"] == OTHER_COMMUNITY_ID,
            -int(item["size"]),
            str(item["label"]),
        ),
    )
    return community_list, community_meta


def _iter_graph_pages() -> list[Path]:
    if GRAPH_CONTENT_DIRS != _DEFAULT_GRAPH_CONTENT_DIRS:
        pages: list[Path] = []
        for root in GRAPH_CONTENT_DIRS:
            if not root.is_dir():
                continue
            for page in sorted(root.rglob("*.md")):
                if page.name != "README.md":
                    pages.append(page)
        return pages
    # 单一数据源：与 export_minimal.collect_paths 保持完全一致，确保所有详情页必入图谱
    return collect_paths(REPO_ROOT)


def _node_type_for_page(page: Path, content: str) -> str:
    rel_parts = page.relative_to(REPO_ROOT).parts
    if rel_parts[0] == "roadmap":
        return "roadmap_page"
    if rel_parts[0] == "references":
        return parse_frontmatter_type(content) or "reference_page"
    if rel_parts[0] == "tech-map":
        return parse_frontmatter_type(content) or "tech_map_node"
    return parse_frontmatter_type(content)


def _build_graph_data() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """扫描所有可访问详情页（wiki / roadmap / references / tech-map），构建节点和边列表。"""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()

    for page in _iter_graph_pages():
        content = page.read_text(encoding="utf-8")
        page_id = str(page.relative_to(REPO_ROOT))
        node_type = _node_type_for_page(page, content)
        node_tags = [str(t).strip().lower() for t in parse_frontmatter_list(content, "tags")]
        meta = parse_frontmatter(content)
        body = strip_frontmatter(content)
        internal_links = extract_internal_links(content, page)
        section = page.relative_to(REPO_ROOT).parts[0]
        # 不同页面类型走各自的健康度规则，避免套用单篇论文原文通读口径
        if section == "roadmap":
            health_score, health_gaps = compute_roadmap_health(content, len(internal_links))
        elif section == "references":
            health_score, health_gaps = compute_reference_health(content, len(internal_links))
        elif section == "tech-map":
            health_score, health_gaps = compute_tech_map_health(content, len(internal_links))
        else:
            health_score, health_gaps = compute_health(content, page)
        node: dict[str, Any] = {
            "id": page_id,
            "detail_id": path_to_id(page, REPO_ROOT),
            "label": extract_title(content) or page.stem,
            "type": node_type,
            # 与详情页使用同一更新时间口径，禁止用导出时的文件 mtime。
            "updated": resolve_page_updated(page, meta),
            "health_score": health_score,
            # 缺项位掩码：图谱浮窗 / 侧栏，以及榜单、更新记录行的悬停提示
            "health_gaps": health_gaps,
            "summary": extract_summary(body, meta),
            "_recency": wiki_recency_date(content, page).isoformat(),
            # 论文节点：type=entity/method 且 frontmatter tags 含 paper（私有标记，写出前剔除）。
            # method 页覆盖 SONIC、BeyondMimic 等升格为深度拆解页的论文，须一并进论文榜单。
            "_is_paper": node_type in ("entity", "method") and "paper" in node_tags,
            # 主题派生输入（私有，写出前剔除）：tags 顺序决定主/次主题
            "_tags": node_tags,
            "_topics": parse_frontmatter_topics(content),
        }
        # 图谱「按开源」着色 / 详情页 ⭐️：关联 sources/repos/ 源码归档，或 frontmatter code: 是 GitHub / GitLab 仓库
        if wiki_has_repo_source(content):
            node["has_repo"] = True
        institutions = derive_node_institutions(content)
        if institutions:
            node["institutions"] = institutions
        if node_type in ("entity", "method") and (
            meta.get("project_id") or is_project_node(page, meta)
        ):
            node["_authors"] = [
                name
                for name in node_authors(page, body, meta, SOURCES_DIR)
                if name.casefold() not in INSTITUTION_NAMES
            ]
        if node_type == "roadmap_page":
            node["route_order"] = extract_route_order(content, page)
            # 路线知识地图节点（各阶段 related_items，与路线页知识地图同源；私有，写出前剔除）
            route_items: list[str] = []
            for stage in parse_roadmap_stages(content, page):
                for item in stage.get("related_items", []):
                    if item not in route_items:
                        route_items.append(item)
            node["_route_items"] = route_items
        nodes.append(node)

        for target in internal_links:
            target_id = str(target.relative_to(REPO_ROOT))
            if page_id == target_id:
                continue
            key = (page_id, target_id)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({"source": page_id, "target": target_id})

    # README 等现存文件未必是图谱节点。提取内链时允许指向这些文件，
    # 但它们不在 _iter_graph_pages() 的节点表中，必须在社区分配/统计前排除悬空边。
    node_ids = {node["id"] for node in nodes}
    edges = [edge for edge in edges if edge["source"] in node_ids and edge["target"] in node_ids]
    for node in nodes:
        if "route_order" in node:
            node["route_order"] = [key for key in node["route_order"] if key in node_ids]
    return nodes, edges


def pack_edges_as_indices(
    nodes: list[dict[str, Any]], edges: list[dict[str, str]]
) -> list[list[int]]:
    """边 {source, target} → [源下标, 目标下标]（按 nodes 顺序）。端点不在 nodes 里的边丢弃并告警。"""
    index = {str(node["id"]): i for i, node in enumerate(nodes)}
    packed: list[list[int]] = []
    dropped = 0
    for edge in edges:
        src = index.get(str(edge["source"]))
        dst = index.get(str(edge["target"]))
        if src is None or dst is None:
            dropped += 1
            continue
        packed.append([src, dst])
    if dropped:
        print(f"⚠️  {dropped} 条边的端点不在节点表中，已丢弃", file=sys.stderr)
    return packed


def pack_activity_days_compact(
    days: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """wiki-activity 紧凑格式：节点元数据只存一份，每日只存 [detail_id, action]。

    同一节点在各日的 label / type / path / has_repo / community_label 相同（均取自当前节点），
    3.4 万条引用重复这些字段占了文件的大头。没有 action 的引用写成 [detail_id]。
    """
    node_index: dict[str, dict[str, Any]] = {}
    packed_days: list[dict[str, Any]] = []
    for day in days:
        refs: list[list[str]] = []
        for node in day.get("nodes", []):
            detail_id = str(node["detail_id"])
            meta = {k: v for k, v in node.items() if k not in ("detail_id", "action")}
            node_index.setdefault(detail_id, meta)
            action = node.get("action")
            refs.append([detail_id, action] if action else [detail_id])
        packed_days.append({**day, "nodes": refs})
    return node_index, packed_days


def route_health_distribution(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """路线知识地图实际收录节点：同一份去重清单生成健康度与各堆叠维度。"""
    by_detail = {str(n["detail_id"]): n for n in nodes}
    out: list[dict[str, Any]] = []
    for route in nodes:
        seen: set[str] = set()
        included: list[dict[str, Any]] = []
        for detail_id in route.get("_route_items") or []:
            if detail_id in seen or detail_id not in by_detail:
                continue
            seen.add(detail_id)
            included.append(by_detail[detail_id])
        if not included:
            continue

        scores = [int(node.get("health_score") or 0) for node in included]
        communities: dict[str, int] = {}
        types: dict[str, int] = {}
        open_count = 0
        for node in included:
            community = str(node.get("community") or "other")
            node_type = str(node.get("type") or "")
            communities[community] = communities.get(community, 0) + 1
            types[node_type] = types.get(node_type, 0) + 1
            open_count += bool(node.get("has_repo"))

        out.append(
            {
                "detail_id": str(route["detail_id"]),
                "label": str(route["label"]),
                "counts": [scores.count(score) for score in range(4)],
                "communities": dict(sorted(communities.items())),
                "types": dict(sorted(types.items())),
                "opensource": {"open": open_count, "closed": len(included) - open_count},
            }
        )
    return out


def _group_hubs(
    ranked_all: list[dict[str, Any]], total_degree: dict[str, int], field: str
) -> list[dict[str, Any]]:
    """每个归属各计一次完整度数。成员仅存全站榜下标，保持降序并避免重复传输节点。"""
    groups: dict[str, dict[str, Any]] = {}
    for index, node in enumerate(ranked_all):
        seen: set[str] = set()
        for name in node.get(field, []):
            key = name.casefold()
            if key in seen:
                continue
            seen.add(key)
            if key not in groups:
                label = (
                    INSTITUTION_REGISTRY.get(key, {}).get("label", name)
                    if field == "institutions"
                    else name
                )
                groups[key] = {"id": key, "label": label, "degree": 0, "size": 0, "members": []}
            group = groups[key]
            group["members"].append(index)
            group["degree"] += total_degree[node["id"]]
            group["size"] += 1
    return sorted(groups.values(), key=lambda group: (-group["degree"], group["id"]))


def _top_groups(groups: list[dict[str, Any]], *, by_nodes: bool = False) -> list[dict[str, Any]]:
    # 从全量取前十。稳定排序让节点数相同的条目沿用互链榜的先后顺序。
    if by_nodes:
        groups = sorted(groups, key=lambda group: -group["size"])
    return [{k: v for k, v in group.items() if k != "members"} for group in groups[:10]]


def _compute_graph_stats(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
    communities: list[dict[str, Any]],
    community_meta: dict[str, dict[str, Any]],
    *,
    latest_nodes_max: int = LATEST_NODES_DEFAULT,
) -> dict[str, Any]:
    """计算图谱统计数据并写入 graph-stats.json。"""
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    out_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    for edge in edges:
        out_degree[edge["source"]] = out_degree.get(edge["source"], 0) + 1
        in_degree[edge["target"]] = in_degree.get(edge["target"], 0) + 1

    total_degree = {
        node["id"]: in_degree.get(node["id"], 0) + out_degree.get(node["id"], 0) for node in nodes
    }

    community_labels = _community_label_map(community_meta)

    def _hub_entry(node: dict[str, Any]) -> dict[str, Any]:
        # detail_id / type / community_label / has_repo：与「最新知识节点」行格式对齐
        entry: dict[str, Any] = {
            "id": node["id"],
            "detail_id": _wiki_node_detail_id(node["id"]),
            "label": node["label"],
            "type": node.get("type") or "",
            "degree": total_degree[node["id"]],
        }
        if node.get("has_repo"):
            entry["has_repo"] = True
        community_label = _community_label_for_node(node, community_labels)
        if community_label:
            entry["community_label"] = community_label
        entry.update(_health_fields(node))
        return entry

    ranked_all = sorted(nodes, key=lambda node: (-total_degree.get(node["id"], 0), str(node["id"])))
    hub_list = [_hub_entry(node) for node in ranked_all[:10]]

    paper_nodes = [node for node in nodes if node.get("_is_paper")]
    ranked_papers = sorted(
        paper_nodes, key=lambda node: (-total_degree.get(node["id"], 0), str(node["id"]))
    )
    paper_hub_list = [_hub_entry(node) for node in ranked_papers[:10]]
    # 社区按规模降序（不含空的 other）；首页「社区」标签取各社区前 10，与全站榜单同序
    ranked_communities = [
        meta
        for meta in sorted(
            community_meta.values(), key=lambda item: (-int(item["size"]), str(item["id"]))
        )
        if meta["id"] != OTHER_COMMUNITY_ID and int(meta["size"]) > 0
    ]
    community_top_nodes: dict[str, list[dict[str, Any]]] = {}
    for node in ranked_all:
        members = community_top_nodes.setdefault(str(node.get("community") or ""), [])
        if len(members) < 10:
            members.append(node)
    community_hub_list = [
        {
            "id": meta["id"],
            "label": meta["label"],
            "size": int(meta["size"]),
            "hubs": [_hub_entry(node) for node in community_top_nodes.get(meta["id"], [])],
        }
        for meta in ranked_communities
    ]
    # 完整榜单供 hubs.html；graph-stats 仍只保留 Top-10 以控制入库体积
    institutions = _group_hubs(ranked_all, total_degree, "institutions")
    authors = _group_hubs(ranked_all, total_degree, "_authors")
    stats_hub_rankings = {
        "institutions": institutions,
        "authors": authors,
        "all": [_hub_entry(node) for node in ranked_all],
        "paper": [_hub_entry(node) for node in ranked_papers],
        # 社区榜单：hubs.html?community=<id> 按 community_label 从 all 中筛出；按规模降序
        "communities": [
            {"id": meta["id"], "label": meta["label"], "size": int(meta["size"])}
            for meta in ranked_communities
        ],
    }

    orphans = [
        {"id": node["id"], "label": node["label"], "out_degree": out_degree.get(node["id"], 0)}
        for node in nodes
        if in_degree.get(node["id"], 0) == 0
    ]

    type_dist: dict[str, int] = {}
    for node in nodes:
        node_type = node.get("type") or "unknown"
        type_dist[node_type] = type_dist.get(node_type, 0) + 1

    community_dist = {
        meta["label"]: int(meta["size"])
        for meta in sorted(community_meta.values(), key=lambda item: -int(item["size"]))
    }

    community_sizes = [
        int(meta["size"]) for meta in community_meta.values() if meta["id"] != OTHER_COMMUNITY_ID
    ]
    singleton_communities = [
        meta["label"]
        for meta in community_meta.values()
        if int(meta["size"]) < 3 and meta["id"] != OTHER_COMMUNITY_ID
    ]
    largest_size = max(community_sizes, default=0)
    largest_ratio = round(largest_size / max(len(nodes), 1), 3)

    latest_wiki_nodes: list[dict[str, Any]] = resolve_latest_wiki_nodes(
        nodes,
        max_items=latest_nodes_max,
        community_labels=_community_label_map(community_meta),
    )
    # 首页展示最近五条新增的首句，复用节点摘要，避免首屏另取全库索引或正文。
    recent = [item for item in latest_wiki_nodes if item.get("action") == "added"][:5]
    previews = {item["path"]: item for item in recent}
    for node in nodes:
        if node["id"] not in previews:
            continue
        summary = extract_plain_summary("", {"summary": node.get("summary")})
        if summary:
            sentence = re.split(r"(?<=[。！？])|(?<=[.!?])\s+", summary, maxsplit=1)[0]
            if re.search(r"[\u4e00-\u9fff]$", sentence):
                sentence += "。"
            previews[node["id"]]["summary"] = (
                sentence if len(sentence) <= 180 else sentence[:179] + "…"
            )
    if not latest_wiki_nodes and nodes:
        best = max(
            nodes,
            key=lambda n: (date.fromisoformat(str(n["_recency"])), str(n["id"])),
        )
        latest_wiki_nodes = [
            {
                "path": best["id"],
                "detail_id": _wiki_node_detail_id(best["id"]),
                "label": best["label"],
                "type": best.get("type") or "",
                "recency": best["_recency"],
                "source": "recency",
            }
        ]
    latest_wiki_node: dict[str, Any] | None = latest_wiki_nodes[0] if latest_wiki_nodes else None

    stats = {
        "route_health": route_health_distribution(nodes),
        "generated_at": date.today().isoformat(),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "community_count": len(communities),
        "communities": [
            {
                "id": str(c["id"]),
                "label": str(c.get("label") or c["id"]),
                "size": int(c.get("size") or 0),
            }
            for c in communities
        ],
        "top_hubs": hub_list,
        "top_paper_hubs": paper_hub_list,
        "top_community_hubs": community_hub_list,
        "top_institution_hubs": _top_groups(institutions),
        "top_institution_hubs_by_nodes": _top_groups(institutions, by_nodes=True),
        "top_author_hubs": _top_groups(authors),
        "top_author_hubs_by_nodes": _top_groups(authors, by_nodes=True),
        "orphan_nodes": orphans,
        "type_distribution": dict(sorted(type_dist.items(), key=lambda x: x[1], reverse=True)),
        "community_distribution": community_dist,
        "community_quality": {
            "singleton_communities": singleton_communities,
            "largest_community_ratio": largest_ratio,
            "community_quality_warning": largest_ratio > COMMUNITY_WARNING_RATIO,
        },
        "latest_wiki_nodes": latest_wiki_nodes,
        "latest_wiki_node": latest_wiki_node,
        "_hub_rankings": stats_hub_rankings,
    }
    return stats


def precompute_graph_layout(graph_path: Path) -> list[list[int]] | None:
    """用 Node 跑与前端同参的力模拟（scripts/precompute_graph_layout.cjs），返回每节点 [x, y]。

    无 node 或失败时返回 None，页面回退为首屏在线 warmup（layout 字段可选）。
    """
    node = shutil.which("node")
    if not node:
        print("⚠️ 未找到 node，跳过预计算布局（首屏回退为在线 warmup）")
        return None
    script = REPO_ROOT / "scripts" / "precompute_graph_layout.cjs"
    try:
        result = subprocess.run(
            [node, str(script), str(graph_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"⚠️ 预计算布局失败，跳过：{exc}")
        return None
    if result.stderr.strip():
        print(f"   {result.stderr.strip()}")
    return json.loads(result.stdout)


def build_mini_graph(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
    summaries: list[str],
    communities: list[dict[str, Any]],
    top_n: int = 50,
) -> dict[str, Any]:
    """构建首页 Top-N 连接度预览子图（exports/mini-graph.json），避免首页下载全图与全量摘要。"""
    degree_map: dict[str, int] = {}
    adj: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        src = str(edge["source"])
        dst = str(edge["target"])
        degree_map[src] = degree_map.get(src, 0) + 1
        degree_map[dst] = degree_map.get(dst, 0) + 1
        if src != dst:
            adj[src].append(dst)
            adj[dst].append(src)

    max_degree = max(degree_map.values(), default=1)
    max_degree = max(1, max_degree)

    ranked = sorted(
        nodes,
        key=lambda n: (-degree_map.get(str(n["id"]), 0), str(n["id"])),
    )
    top_ids: set[str] = {str(n["id"]) for n in ranked[:top_n]}

    def _has_neighbor(node_id: str, id_set: set[str]) -> bool:
        return any(nb in id_set for nb in adj.get(node_id, ()))

    dropped = True
    while dropped:
        dropped = False
        for node_id in list(top_ids):
            if not _has_neighbor(node_id, top_ids):
                top_ids.remove(node_id)
                dropped = True

    for cand in ranked:
        if len(top_ids) >= top_n:
            break
        cid = str(cand["id"])
        if cid in top_ids:
            continue
        if _has_neighbor(cid, top_ids):
            top_ids.add(cid)

    mini_nodes: list[dict[str, Any]] = []
    for idx, node in enumerate(nodes):
        nid = str(node["id"])
        if nid not in top_ids:
            continue
        entry: dict[str, Any] = {
            "id": nid,
            "label": node.get("label") or nid,
            "type": node.get("type") or "",
            "community": node.get("community") or "",
            "summary": summaries[idx] if idx < len(summaries) else "",
            "_degree": degree_map.get(nid, 0),
        }
        if node.get("detail_id"):
            entry["detail_id"] = node["detail_id"]
        if node.get("health_score") is not None:
            entry["health_score"] = node["health_score"]
        if node.get("health_gaps") is not None:
            entry["health_gaps"] = node["health_gaps"]
        if node.get("has_repo"):
            entry["has_repo"] = True
        mini_nodes.append(entry)

    mini_edges = [
        {"source": str(e["source"]), "target": str(e["target"])}
        for e in edges
        if e["source"] != e["target"] and e["source"] in top_ids and e["target"] in top_ids
    ]
    return {
        "max_degree": max_degree,
        "communities": communities,
        "nodes": mini_nodes,
        "edges": mini_edges,
    }


TREND_WINDOW_DAYS: tuple[tuple[str, int], ...] = (
    ("7d", 7),
    ("14d", 14),
    ("30d", 30),
    ("90d", 90),
)
_TREND_SKIP_COMMUNITIES = frozenset({"", "其他", "未分类"})


def compute_node_trends(
    activity_days: list[dict[str, Any]],
    *,
    total_nodes: int,
    total_edges: int,
    total_communities: int,
    as_of: str,
    recent_nodes_limit: int = 12,
) -> dict[str, Any]:
    """基于 wiki-activity 口径汇总近期节点增长趋势，供 AI 问答与趋势检索使用。"""
    parsed_days: list[tuple[date, str, dict[str, Any]]] = []
    for day in activity_days:
        raw_date = str(day.get("date") or "")
        try:
            d_obj = date.fromisoformat(raw_date)
        except ValueError:
            continue
        parsed_days.append((d_obj, raw_date, day))

    if not parsed_days:
        return {
            "as_of": as_of,
            "latest_activity_date": "",
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "total_communities": total_communities,
            "windows": {},
            "daily_recent": [],
            "monthly_recent": [],
            "recent_added_nodes": [],
        }

    parsed_days.sort(key=lambda item: item[0])

    # 新增口径与 star-history.html 对齐：按全局最早新增日去重（优先 path，缺省回退 detail_id）
    seen_added_keys: set[str] = set()
    daily_records: list[tuple[date, str, list[dict[str, Any]], int]] = []
    for d_obj, d_str, day in parsed_days:
        raw_nodes = day.get("nodes") or []
        added_nodes_day: list[dict[str, Any]] = []
        inferred_maintained = 0
        for node in raw_nodes:
            if not isinstance(node, dict):
                continue
            action = node.get("action")
            if action == "added":
                detail_id = str(node.get("detail_id") or "")
                path = str(node.get("path") or "")
                dedup_key = path or (f"detail:{detail_id}" if detail_id else "")
                if dedup_key:
                    if dedup_key in seen_added_keys:
                        continue
                    seen_added_keys.add(dedup_key)
                added_nodes_day.append(node)
            elif action:
                inferred_maintained += 1

        raw_maintained = day.get("maintained_count")
        maintained = int(raw_maintained) if isinstance(raw_maintained, int) else inferred_maintained
        daily_records.append((d_obj, d_str, added_nodes_day, maintained))

    latest_date = daily_records[-1][0]
    latest_date_str = daily_records[-1][1]

    windows: dict[str, dict[str, Any]] = {}
    for win_key, win_days in TREND_WINDOW_DAYS:
        start_d = latest_date - timedelta(days=win_days - 1)
        prev_end_d = start_d - timedelta(days=1)
        prev_start_d = start_d - timedelta(days=win_days)

        added_count = 0
        maintained_count = 0
        prev_added = 0
        prev_maintained = 0
        active_days = 0
        open_source_added = 0
        comm_counts: Counter[str] = Counter()
        type_counts: Counter[str] = Counter()

        for d_obj, _d_str, added_nodes_day, day_maintained in daily_records:
            if start_d <= d_obj <= latest_date:
                day_added = len(added_nodes_day)
                added_count += day_added
                maintained_count += day_maintained
                if day_added + day_maintained > 0:
                    active_days += 1
                for node in added_nodes_day:
                    if node.get("has_repo"):
                        open_source_added += 1
                    short_comm = community_short_label(str(node.get("community_label") or ""))
                    if short_comm not in _TREND_SKIP_COMMUNITIES:
                        comm_counts[short_comm] += 1
                    node_type = str(node.get("type") or "unknown")
                    type_counts[node_type] += 1
            elif prev_start_d <= d_obj <= prev_end_d:
                prev_added += len(added_nodes_day)
                prev_maintained += day_maintained

        top_comms = [
            {"label": label, "added": count}
            for label, count in sorted(comm_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        ]
        type_breakdown = dict(sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        windows[win_key] = {
            "days": win_days,
            "start_date": start_d.isoformat(),
            "end_date": latest_date_str,
            "added": added_count,
            "prev_added": prev_added,
            "maintained": maintained_count,
            "prev_maintained": prev_maintained,
            "active_days": active_days,
            "open_source_added": open_source_added,
            "top_communities": top_comms,
            "type_breakdown": type_breakdown,
        }

    daily_recent = [
        {"date": d_str, "added": len(added_nodes_day), "maintained": day_maintained}
        for _d_obj, d_str, added_nodes_day, day_maintained in daily_records
        if len(added_nodes_day) + day_maintained > 0
    ][-14:]

    monthly_agg: dict[str, list[int]] = {}
    for _d_obj, d_str, added_nodes_day, day_maintained in daily_records:
        month = d_str[:7]
        bucket = monthly_agg.setdefault(month, [0, 0])
        bucket[0] += len(added_nodes_day)
        bucket[1] += day_maintained
    monthly_recent = [
        {"month": m, "added": counts[0], "maintained": counts[1]}
        for m, counts in sorted(monthly_agg.items())[-6:]
    ]

    recent_added_nodes: list[dict[str, Any]] = []
    seen_recent_ids: set[str] = set()
    for _d_obj, d_str, added_nodes_day, _day_maintained in reversed(daily_records):
        for node in added_nodes_day:
            detail_id = str(node.get("detail_id") or "")
            if detail_id:
                if detail_id in seen_recent_ids:
                    continue
                seen_recent_ids.add(detail_id)
            entry: dict[str, Any] = {
                "detail_id": detail_id,
                "label": str(node.get("label") or detail_id),
                "date": d_str,
                "type": str(node.get("type") or ""),
            }
            short_comm = community_short_label(str(node.get("community_label") or ""))
            if short_comm not in _TREND_SKIP_COMMUNITIES:
                entry["community_label"] = short_comm
            if node.get("has_repo"):
                entry["has_repo"] = True
            recent_added_nodes.append(entry)
            if len(recent_added_nodes) >= recent_nodes_limit:
                break
        if len(recent_added_nodes) >= recent_nodes_limit:
            break

    return {
        "as_of": as_of,
        "latest_activity_date": latest_date_str,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "total_communities": total_communities,
        "windows": windows,
        "daily_recent": daily_recent,
        "monthly_recent": monthly_recent,
        "recent_added_nodes": recent_added_nodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 wiki 内链图谱与统计。")
    parser.add_argument(
        "--latest-nodes-max",
        type=int,
        default=None,
        help=(
            "latest_wiki_nodes 最多保留的节点数 "
            f"（默认 {LATEST_NODES_DEFAULT}，上限 {LATEST_NODES_CAP}；"
            f"亦可通过环境变量 {LATEST_NODES_ENV_VAR} 设置）。"
        ),
    )
    args = parser.parse_args()
    latest_nodes_max = resolve_latest_nodes_max(args.latest_nodes_max)

    nodes, edges = _build_graph_data()
    communities, community_meta = assign_communities(nodes, edges)
    warn_nonconforming_community_hub_names(community_meta)
    warn_nonconforming_institution_labels()

    stats = _compute_graph_stats(
        nodes, edges, communities, community_meta, latest_nodes_max=latest_nodes_max
    )
    hub_rankings = stats.pop("_hub_rankings")

    # activity：节点最近一次 git 触达日（口径对齐「更新记录」页），
    # 供图谱「更新明度渐变」着色；从未出现在 git/日志中的节点不写出。
    # added：节点 git 首次加入日（A），供图谱「更新时间 Top N」默认仅计新增。
    last_log_dates = wiki_last_activity_dates(nodes)
    added_dates = wiki_added_dates(nodes)
    for node in nodes:
        node.pop("_is_paper", None)
        node.pop("_authors", None)
        node.pop("_tags", None)
        node.pop("_topics", None)
        node.pop("_topic_source", None)
        node.pop("_route_items", None)
        # recency（导出时 mtime）全表同值，不再写出；更新明度 / Top N 用下面的 activity / added
        node.pop("_recency", None)
        added = added_dates.get(str(node["id"]))
        if added:
            node["added"] = added
        last_activity = last_log_dates.get(str(node["id"]))
        if last_activity:
            node["activity"] = last_activity

    activity_days = wiki_activity(nodes, community_labels=_community_label_map(community_meta))

    institutions = build_institutions_summary(nodes)

    summaries = [str(node.pop("summary", "") or "") for node in nodes]

    graph: dict[str, Any] = {
        "nodes": nodes,
        "edge_format": "index",
        "edges": pack_edges_as_indices(nodes, edges),
        "communities": communities,
        "institutions": institutions,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(graph, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"✅ link-graph.json: {len(nodes)} nodes, {len(edges)} edges, "
        f"{len(communities)} communities, {len(institutions)} institutions "
        f"→ {OUT_PATH.relative_to(REPO_ROOT)}"
    )
    SUMMARIES_PATH.write_text(
        json.dumps(summaries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"✅ link-graph-summaries.json: {len(summaries)} 条 → {SUMMARIES_PATH.relative_to(REPO_ROOT)}"
    )
    mini_graph_payload = build_mini_graph(nodes, edges, summaries, communities)
    MINI_GRAPH_PATH.write_text(
        json.dumps(mini_graph_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"✅ mini-graph.json: {len(mini_graph_payload['nodes'])} nodes / "
        f"{len(mini_graph_payload['edges'])} edges → {MINI_GRAPH_PATH.relative_to(REPO_ROOT)}"
    )
    layout = precompute_graph_layout(OUT_PATH)
    if layout is not None:
        graph["layout"] = layout
        graph["layout_resolved"] = True
        OUT_PATH.write_text(
            json.dumps(graph, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        print(f"✅ link-graph.json: 已写入预计算布局 layout（{len(layout)} 节点）")

    # 图谱页加载进度条的分母：gzip 下发时 Content-Length 是压缩后字节数，页面流里数到的是原始字节数
    stats["link_graph_bytes"] = OUT_PATH.stat().st_size
    stats["node_trends"] = compute_node_trends(
        activity_days,
        total_nodes=int(stats["node_count"]),
        total_edges=int(stats["edge_count"]),
        total_communities=int(stats["community_count"]),
        as_of=str(stats["generated_at"]),
    )
    STATS_PATH.write_text(
        json.dumps(stats, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    orphans = stats["orphan_nodes"]
    hub_list = stats["top_hubs"]
    print(
        f"✅ graph-stats.json: {len(orphans)} orphans, "
        f"top hub='{hub_list[0]['label'] if hub_list else '-'}' → {STATS_PATH.relative_to(REPO_ROOT)}"
    )

    hub_rankings_payload = {
        "generated_at": stats["generated_at"],
        "node_count": stats["node_count"],
        "edge_count": stats["edge_count"],
        **hub_rankings,
    }
    HUB_RANKINGS_PATH.write_text(
        json.dumps(hub_rankings_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"✅ hub-rankings.json: {len(hub_rankings['all'])} all / "
        f"{len(hub_rankings['paper'])} paper → {HUB_RANKINGS_PATH.relative_to(REPO_ROOT)}"
    )

    activity_source = "git" if collect_wiki_git_history().touches_by_date else "log.md"
    activity_node_index, activity_days_compact = pack_activity_days_compact(activity_days)
    activity = {
        "generated_at": stats["generated_at"],
        "source": activity_source,
        "format": "compact-v1",
        "node_index": activity_node_index,
        "days": activity_days_compact,
    }
    ACTIVITY_PATH.write_text(
        json.dumps(activity, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"✅ wiki-activity.json: {len(activity_days)} days, "
        f"{sum(d['count'] for d in activity_days)} node refs "
        f"→ {ACTIVITY_PATH.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
