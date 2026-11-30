#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml
from utils.community_labels import community_search_aliases_for_path
from utils.paths import path_to_id

REPO_ROOT = Path(__file__).resolve().parents[1]
WIKI_DIR = REPO_ROOT / "wiki"

# ⚡ Bolt Optimization: Cache REPO_PARTS_LEN and use direct path slicing `path.parts[REPO_PARTS_LEN:]`
# instead of `path.relative_to(REPO_ROOT)` to avoid expensive Path instantiation and string validation in hot loops.
REPO_PARTS_LEN = len(REPO_ROOT.parts)

MIXED_TOKEN_RE = re.compile(r"[A-Za-z0-9_+\-.]+|[\u4e00-\u9fff]+")

TOKEN_SYNONYMS = {
    "稳定性": ["stability", "balance", "robustness"],
    "稳定": ["stability", "stable"],
    "运动控制": ["control", "locomotion", "motor-control"],
    "控制": ["control", "controller"],
    "腿足": ["legged", "biped", "humanoid", "locomotion"],
    "步态": ["gait", "locomotion"],
    "强化学习": ["rl", "reinforcement-learning"],
    "模仿学习": ["il", "imitation-learning", "behavior-cloning"],
    "行为克隆": ["behavior-cloning", "bc", "imitation-learning"],
    "李雅普诺夫": ["lyapunov", "stability"],
    "语义": ["semantic", "meaning"],
    "人形": ["humanoid"],
    "全身控制": ["wbc", "whole-body-control"],
    "模型预测控制": ["mpc", "model-predictive-control"],
}


def _normalize_frontmatter_value(value: Any) -> str | list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return str(value)


def parse_frontmatter(content: str) -> dict[str, str | list[str]]:
    if not content.startswith("---"):
        return {}
    end = content.find("\n---", 3)
    if end == -1:
        return {}
    block = content[3:end].strip()
    if not block:
        return {}
    try:
        if hasattr(yaml, "CSafeLoader"):
            parsed = yaml.load(block, Loader=yaml.CSafeLoader)
        else:
            parsed = yaml.safe_load(block)
    except yaml.YAMLError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    fm: dict[str, str | list[str]] = {}
    for key, value in parsed.items():
        if not isinstance(key, str):
            continue
        normalized = _normalize_frontmatter_value(value)
        if normalized is not None:
            fm[key] = normalized
    return fm


def strip_frontmatter(content: str) -> str:
    if not content.startswith("---"):
        return content
    end = content.find("\n---", 3)
    if end == -1:
        return content
    return content[end + 4 :].lstrip()


def extract_title(body: str, fallback: str = "") -> str:
    match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    if not match:
        return fallback
    # 站点标题不经 Markdown 渲染；还原 H1 中的转义（如 A\* → A*）
    title = match.group(1).strip()
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", title)


_SUMMARY_LABELS = {
    "首屏导读",
    "核心概念",
    "学习目标",
    "一句话定义",
    "一句话总结",
    "概述",
    "简介",
    "导读",
    "overview",
    "introduction",
    "summary",
}


def _plain_summary(line: str) -> str:
    """Remove Markdown presentation while retaining visible link and inline-code text."""
    line = re.sub(r"^\s*(?:>\s*)+", "", line)
    line = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", line)
    line = re.sub(r"(\x60+)(.+?)\1", r"\2", line)
    line = re.sub(r"(\*\*|__|~~)(.+?)\1", r"\2", line)
    line = re.sub(r"(?<![\w\\])([*_])(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", line)
    line = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", line)
    return re.sub(r"\s+", " ", line).strip()


def _is_summary_label(text: str) -> bool:
    return (
        not text
        or text.endswith(("：", ":"))
        or text.rstrip("：:").strip().lower() in _SUMMARY_LABELS
        or bool(re.fullmatch(r"type:\s*[\w-]+[。.]?", text, re.IGNORECASE))
    )


def extract_summary(body: str, fm: dict | None = None) -> str:
    fm = fm or {}
    for key in ("summary", "description"):
        raw = fm.get(key)
        if isinstance(raw, str):
            summary = _plain_summary(raw)
            if not _is_summary_label(summary):
                return summary

    fence = ""
    in_comment = False
    in_guide = False
    guide_items: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if in_comment or line.startswith("<!--"):
            in_comment = "-->" not in line
            continue
        marker = re.match(r"^(\x60{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker.group()
            elif line.startswith(fence) and not line[len(fence) :].strip(fence[0]).strip():
                fence = ""
            continue
        if fence or not line:
            continue
        if (
            in_guide
            and guide_items
            and (line.startswith("#") or not line.startswith(("- ", "* ", "+ ")))
        ):
            break
        if line.startswith(("#", "|")) or re.fullmatch(r"[-*_]{3,}", line):
            continue
        summary = _plain_summary(line)
        if summary.rstrip("：:") == "首屏导读":
            in_guide = True
            continue
        if _is_summary_label(summary):
            continue
        if in_guide:
            # The roadmap's audience and learning path form a useful standalone preview.
            if summary.startswith(("为谁：", "为谁:", "路径：", "路径:")):
                guide_items.append(re.split(r"[：:]", summary, maxsplit=1)[1].strip())
                if len(guide_items) == 2:
                    break
                continue
            if guide_items:
                break
        return summary[:180]
    return " ".join(guide_items)[:180]


def normalize_token(token: str) -> str:
    return token.strip().lower()


def tokenize_text(text: str, *, keep_long_cjk: bool = False) -> List[str]:
    # ⚡ Bolt: Inline normalization and expansion for performance
    # Avoid re.fullmatch by checking the first character range since MIXED_TOKEN_RE extracts CJK sequences alone
    # ⚡ Bolt: Avoid redundant loop allocations by expanding synonyms in-place
    tokens: List[str] = []
    synonyms = TOKEN_SYNONYMS
    for raw in MIXED_TOKEN_RE.findall(text or ""):
        if not raw:
            continue
        normalized = raw.lower()
        is_cjk = "\u4e00" <= raw[0] <= "\u9fff"
        # 超长连续中文整句（>4 字）在 BM25 中几乎只匹配当前段落，直接入词表会占满全库 df 词典；
        # 仅保留 <=4 字短词、人工别名（keep_long_cjk）与已知同义词全称，长短语由单字 + bigram 覆盖。
        if keep_long_cjk or not is_cjk or len(normalized) <= 4 or normalized in synonyms:
            tokens.append(normalized)
        if normalized in synonyms:
            tokens.extend(synonyms[normalized])

        if is_cjk:
            length = len(normalized)
            if length > 1:
                for char in normalized:
                    tokens.append(char)
                    if char in synonyms:
                        tokens.extend(synonyms[char])
            if length > 2:
                for i in range(length - 1):
                    bigram = normalized[i : i + 2]
                    tokens.append(bigram)
                    if bigram in synonyms:
                        tokens.extend(synonyms[bigram])
    return tokens


def truncate_for_embedding(text: str, max_tokens: int = 512) -> str:
    tokens: List[str] = []
    for raw in MIXED_TOKEN_RE.findall(text or ""):
        if raw and "\u4e00" <= raw[0] <= "\u9fff":
            tokens.extend(list(raw))
        else:
            tokens.append(raw)
        if len(tokens) >= max_tokens:
            break
    return " ".join(tokens[:max_tokens])


def page_type_for_path(path: Path, fm: dict) -> str:
    if fm.get("type"):
        return str(fm["type"])
    parts = path.parts[REPO_PARTS_LEN:]
    if len(parts) >= 2 and parts[0] == "wiki":
        mapping = {
            "concepts": "concept",
            "methods": "method",
            "tasks": "task",
            "comparisons": "comparison",
            "overview": "overview",
            "formalizations": "formalization",
            "queries": "query",
            "entities": "entity",
        }
        return mapping.get(parts[1], parts[1])
    if parts[0] == "roadmap":
        return "roadmap"
    if parts[0] == "references":
        return "reference"
    if parts[0] == "tech-map":
        return "tech_map_node"
    return ""


def infer_path_tags(path: Path, fm: dict) -> List[str]:
    tags = fm.get("tags", [])
    if isinstance(tags, str):
        tags = [tags]
    parts = path.parts[REPO_PARTS_LEN:]
    if parts[0] == "tech-map":
        tags = list(tags) + ["tech-map"]
        if len(parts) >= 3 and parts[1] == "modules":
            tags.append(parts[2])
    elif parts[0] == "roadmap":
        tags = list(tags) + ["roadmap"]
    elif parts[0] == "references" and len(parts) >= 2:
        tags = list(tags) + [parts[1]]
    seen = set()
    out = []
    for tag in tags:
        value = str(tag).strip()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def infer_search_aliases(path: Path, fm: dict) -> List[str]:
    path_str = "/".join(path.parts[REPO_PARTS_LEN:])
    seen: set[str] = set()
    out: List[str] = []

    def add(value: str) -> None:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)

    raw_aliases = fm.get("search_aliases", [])
    if isinstance(raw_aliases, str):
        raw_aliases = [raw_aliases]
    for alias in raw_aliases or []:
        add(str(alias))

    for alias in community_search_aliases_for_path(path_str):
        add(alias)
    return out


def iter_searchable_paths() -> List[Path]:
    patterns = [
        "wiki/**/*.md",
        "roadmap/*.md",
        "references/papers/*.md",
        "references/repos/*.md",
        "references/benchmarks/*.md",
        "tech-map/overview.md",
        "tech-map/modules/*/*.md",
        "tech-map/research-directions/*.md",
    ]
    paths: List[Path] = []
    for pattern in patterns:
        paths.extend(sorted(REPO_ROOT.glob(pattern)))
    return sorted({path for path in paths if path.name != "README.md"})


def iter_wiki_documents() -> List[Dict]:
    docs: List[Dict] = []
    for path in iter_searchable_paths():
        raw = path.read_text(encoding="utf-8")
        fm = parse_frontmatter(raw)
        body = strip_frontmatter(raw)
        title = extract_title(body, path.stem)
        summary = extract_summary(body, fm)
        tags = infer_path_tags(path, fm)
        search_aliases = infer_search_aliases(path, fm)
        docs.append(
            {
                "id": path_to_id(path, REPO_ROOT),
                "path": "/".join(path.parts[REPO_PARTS_LEN:]),
                "title": title,
                "summary": summary,
                "body": body,
                "frontmatter": fm,
                "page_type": page_type_for_path(path, fm),
                "tags": tags,
                "search_aliases": search_aliases,
            }
        )
    return docs


def token_counts(text: str, *, keep_long_cjk: bool = False) -> Counter:
    return Counter(tokenize_text(text, keep_long_cjk=keep_long_cjk))


def bm25_idf(doc_freq: int, total_docs: int) -> float:
    return math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def _hash_index(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


def hash_embed_text(text: str, dim: int = 256):
    import numpy as np

    vec = np.zeros(dim, dtype=np.float32)
    counts = token_counts(text)
    if not counts:
        return vec
    for token, count in counts.items():
        index, sign = _hash_index(token, dim)
        vec[index] += sign * float(count)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def hash_embed_texts(texts: Iterable[str], dim: int = 256):
    import numpy as np

    vectors = [hash_embed_text(text, dim=dim) for text in texts]
    if not vectors:
        return np.zeros((0, dim), dtype=np.float32)
    return np.vstack(vectors).astype(np.float32)
