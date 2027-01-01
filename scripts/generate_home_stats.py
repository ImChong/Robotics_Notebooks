#!/usr/bin/env python3
"""generate_home_stats.py — 生成首页 Hero 统计所需的轻量 JSON。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from utils.community_labels import community_short_label

REPO_ROOT = Path(__file__).parent.parent
GRAPH_STATS_PATH = REPO_ROOT / "exports" / "graph-stats.json"
OUT_PATH = REPO_ROOT / "exports" / "home-stats.json"

# 首页热门主题 chips：取图谱社区规模 Top-N（排除“其他”兜底社区）
OTHER_COMMUNITY_LABEL = "其他（Other） 社区"
TOP_COMMUNITIES_LIMIT = 6


def all_communities(graph_stats: dict[str, Any]) -> list[dict[str, Any]]:
    """从 graph-stats.communities 提取完整社区清单，供首页搜索下拉直接填充，免去首屏拉取全图。"""
    raw = graph_stats.get("communities")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        out.append(
            {
                "id": str(item["id"]),
                "label": str(item.get("label") or item["id"]),
                "size": int(item.get("size") or 0),
            }
        )
    return out


def top_communities(
    graph_stats: dict[str, Any],
    limit: int = TOP_COMMUNITIES_LIMIT,
) -> list[dict[str, Any]]:
    """从 community_distribution（label→size）取规模 Top-N，供首页热门主题 chips 消费。"""
    dist = graph_stats.get("community_distribution")
    if not isinstance(dist, dict):
        return []
    ranked = sorted(
        (
            (str(label), int(size))
            for label, size in dist.items()
            if str(label) != OTHER_COMMUNITY_LABEL
        ),
        key=lambda item: (-item[1], item[0]),
    )
    return [{"label": community_short_label(label), "size": size} for label, size in ranked[:limit]]


def hub_entries(graph_stats: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """从 graph-stats 的 top_hubs / top_paper_hubs 提取首页互链枢纽所需字段。"""
    hubs = graph_stats.get(key)
    if not isinstance(hubs, list):
        return []
    out: list[dict[str, Any]] = []
    for hub in hubs:
        if not isinstance(hub, dict) or not hub.get("detail_id"):
            continue
        entry: dict[str, Any] = {
            "detail_id": str(hub["detail_id"]),
            "label": str(hub.get("label") or hub["detail_id"]),
            "type": str(hub.get("type") or ""),
            "degree": int(hub.get("degree") or 0),
        }
        # 与「最新知识节点」行一致：开源星标 + 社区标签
        if hub.get("has_repo"):
            entry["has_repo"] = True
        community_label = hub.get("community_label")
        if community_label:
            entry["community_label"] = str(community_label)
        # 行内健康度小条：得分 + 缺项位掩码（见 generate_link_graph.compute_health）
        if hub.get("health_score") is not None:
            entry["health_score"] = int(hub["health_score"])
            entry["health_gaps"] = int(hub.get("health_gaps") or 0)
        out.append(entry)
    return out


def community_hub_entries(graph_stats: dict[str, Any]) -> list[dict[str, Any]]:
    """首页互链枢纽「社区」标签：各社区前 10，社区名取短名；行内同属该社区，去掉逐行社区标签。"""
    groups = graph_stats.get("top_community_hubs")
    if not isinstance(groups, list):
        return []
    out: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict) or not group.get("id"):
            continue
        hubs = hub_entries({"hubs": group.get("hubs")}, "hubs")
        for hub in hubs:
            hub.pop("community_label", None)
        if hubs:
            out.append(
                {
                    "id": str(group["id"]),
                    "label": community_short_label(str(group.get("label") or group["id"])),
                    "size": int(group.get("size") or 0),
                    "hubs": hubs,
                }
            )
    return out


def build_payload(
    graph_stats: dict[str, Any],
    coverage: dict[str, int],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "generated_at": graph_stats.get("generated_at"),
        "node_count": graph_stats.get("node_count"),
        "edge_count": graph_stats.get("edge_count"),
        "coverage": {
            "covered": int(coverage["covered"]),
            "total": int(coverage["total"]),
            "percent": int(coverage["percent"]),
        },
    }
    latest_nodes = graph_stats.get("latest_wiki_nodes")
    latest = graph_stats.get("latest_wiki_node")
    if latest_nodes:
        payload["latest_wiki_nodes"] = latest_nodes
    if latest:
        payload["latest_wiki_node"] = latest
    communities = top_communities(graph_stats)
    if communities:
        payload["top_communities"] = communities
    full_communities = all_communities(graph_stats)
    if full_communities:
        payload["communities"] = full_communities
    top_hubs = hub_entries(graph_stats, "top_hubs")
    if top_hubs:
        payload["top_hubs"] = top_hubs
    top_paper_hubs = hub_entries(graph_stats, "top_paper_hubs")
    if top_paper_hubs:
        payload["top_paper_hubs"] = top_paper_hubs
    top_community_hubs = community_hub_entries(graph_stats)
    if top_community_hubs:
        payload["top_community_hubs"] = top_community_hubs
    for key in (
        "top_institution_hubs",
        "top_institution_hubs_by_nodes",
        "top_author_hubs",
        "top_author_hubs_by_nodes",
    ):
        if graph_stats.get(key):
            payload[key] = graph_stats[key]
    return payload


def write_home_stats(coverage: dict[str, int] | None = None) -> dict[str, Any]:
    """写入 exports/home-stats.json。coverage 为空时内部跑一次 lint（兼容 make sync-stats）。"""
    if not GRAPH_STATS_PATH.exists():
        print(f"Missing {GRAPH_STATS_PATH}. Run make graph first.", file=sys.stderr)
        sys.exit(1)

    graph_stats = json.loads(GRAPH_STATS_PATH.read_text(encoding="utf-8"))
    if coverage is None:
        import lint_wiki

        coverage = lint_wiki.compute_ingest_coverage()

    payload = build_payload(graph_stats, coverage)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT_PATH} with graph={payload['node_count']} nodes/"
        f"{payload['edge_count']} edges, coverage="
        f"{payload['coverage']['covered']}/{payload['coverage']['total']}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="生成首页 Hero 统计 JSON")
    parser.add_argument(
        "--coverage-json",
        help="复用 lint 覆盖率 JSON（键：covered/total/percent），避免重复跑 lint_wiki",
    )
    args = parser.parse_args()

    coverage: dict[str, int] | None = None
    if args.coverage_json:
        coverage = json.loads(Path(args.coverage_json).read_text(encoding="utf-8"))
    write_home_stats(coverage=coverage)


if __name__ == "__main__":
    main()
