"""机构和个人贡献者的归属、全额计分与首页轻量榜单。"""

from pathlib import Path

import generate_home_stats as home
import generate_link_graph as graph
from check_project_nodes import is_project_node
from hub_authors import node_authors


def test_legacy_projects_do_not_require_a_paper_tag() -> None:
    page = Path("wiki/methods/demo.md")
    assert is_project_node(page, {"arxiv": "2401.10000"})
    assert is_project_node(page, {"code": "https://github.com/example/demo"})
    assert not is_project_node(page, {"tags": ["control"], "authors": ["Jane Doe"]})


def test_byline_and_matched_paper_only(tmp_path: Path) -> None:
    page = tmp_path / "wiki/entities/paper-one.md"
    root = tmp_path / "sources"
    papers = root / "papers"
    papers.mkdir(parents=True)
    (papers / "original.md").write_text("- **作者：** Ada Lovelace、Alan Turing（MIT，通讯）\n")
    (papers / "one.md").write_text(
        "arXiv:2401.10000v2\n- **作者：** Marie Curie*, Ada Lovelace et al.\n"
        "## 参考\n- **作者：** Referenced Author"
    )
    (papers / "two.md").write_text("arXiv:2401.20000\n- **作者：** Other Author")
    (tmp_path / "outside.md").write_text("作者：Outside Author")
    meta = {
        "arxiv": "2401.10000",
        "original": "../../sources/papers/original.md",
        "sources": [
            "../../sources/papers/one.md",
            "../../sources/papers/two.md",
            "../../outside.md",
        ],
    }
    body = (
        "| **作者** | [Ada Lovelace](https://example.org)、李明、René D’Angelo† 等 |\n"
        "| 作者 | Martel Team，详细分组和机构归属见报告 |\n"
        "| 作者 | Ada Lovelace 等，前三位共同一作 |\n"
        "- **作者：** Marie Curie；单位：Anyverse Dynamics\n"
        "| 作者单位 | Example Company |\n| 作者 | Other Column | Third Column |\n"
        "~~~\n作者：Code Example\n~~~\n## 参考来源\n- 作者：Referenced Author"
    )
    assert set(node_authors(page, body, meta, root)) == {
        "Ada Lovelace",
        "Alan Turing",
        "Marie Curie",
        "李明",
        "René D'Angelo",
    }


def test_project_authors_override_and_exclusions(tmp_path: Path) -> None:
    page = tmp_path / "wiki/entities/project-demo.md"
    root = tmp_path / "sources"
    (root / "repos").mkdir(parents=True)
    (root / "repos/demo.md").write_text(
        "- **作者：** Jane Doe、Demo Team、Robotics Lab、Open X-Embodiment Collaboration\n"
        "- **作者与机构：** 陈小明、赵华；清华大学\n- **维护者：** Example Maintainer"
    )
    meta = {"original": "../../sources/repos/demo.md"}
    assert node_authors(page, "", meta, root) == ["Jane Doe", "陈小明", "赵华"]
    assert node_authors(page, "", {**meta, "authors": ["王小明", "Jane Doe"]}, root) == [
        "王小明",
        "Jane Doe",
    ]
    assert node_authors(page, "", {**meta, "authors": []}, root) == []


def test_full_credit_dedup_and_member_order(monkeypatch) -> None:
    monkeypatch.setattr(graph, "resolve_latest_wiki_nodes", lambda *a, **kw: [])
    mit = graph.derive_node_institutions(
        "---\ninstitutions: [MIT, Massachusetts Institute of Technology, nvidia]\n---\n"
    )
    assert mit == ["mit", "nvidia"]
    nodes = [
        {
            "id": f"wiki/entities/{key}.md",
            "detail_id": f"wiki-entities-{key}",
            "label": key,
            "type": "entity",
            "institutions": institutions,
            "_authors": authors,
            "_recency": "2026-01-01",
        }
        for key, institutions, authors in (
            ("a", mit, ["Ada Lovelace", "ada lovelace", "Jane Doe"]),
            ("b", ["mit", "mit"], ["Ada Lovelace"]),
            ("c", ["nvidia"], ["Jane Doe"]),
            ("d", [], []),
        )
    ]
    edges = [
        {"source": nodes[i]["id"], "target": nodes[j]["id"]}
        for i, j in [(0, 1), (1, 0), (1, 2), (3, 1)]
    ]
    stats = graph._compute_graph_stats(nodes, edges, [], {})
    rankings = stats["_hub_rankings"]
    assert [row["degree"] for row in rankings["all"]] == [4, 2, 1, 1]
    payload = home.build_payload(stats, {"covered": 0, "total": 0, "percent": 0})
    for tab, labels in [
        ("institution", ["mit", "nvidia"]),
        ("author", ["ada lovelace", "jane doe"]),
    ]:
        groups = rankings[tab + "s"]
        assert [g["id"] for g in groups] == labels
        assert [g["degree"] for g in groups] == [6, 3]
        assert [g["size"] for g in groups] == [2, 2]
        assert [g["members"] for g in groups] == [[0, 1], [1, 2]]
        assert payload[f"top_{tab}_hubs"] == [
            {k: v for k, v in g.items() if k != "members"} for g in groups
        ]
        assert payload[f"top_{tab}_hubs_by_nodes"] == payload[f"top_{tab}_hubs"]


def test_only_ten_groups_on_home_and_ties_are_stable() -> None:
    nodes = [{"id": "one", "_authors": [f"Name {i:02}" for i in reversed(range(12))]}]
    nodes.extend([{"id": key, "_authors": ["Other Name"]} for key in ("two", "three")])
    groups = graph._group_hubs(nodes, {"one": 3, "two": 1, "three": 1}, "_authors")
    assert len(groups) == 13
    assert [group["label"] for group in graph._top_groups(groups)] == [
        f"Name {i:02}" for i in range(10)
    ]
    by_nodes = graph._top_groups(groups, by_nodes=True)
    assert len(by_nodes) == 10
    assert by_nodes[0] == {"id": "other name", "label": "Other Name", "degree": 2, "size": 2}
    assert by_nodes[1:] == graph._top_groups(groups)[:9]


def test_ai_surname_is_not_organization(tmp_path: Path) -> None:
    page = tmp_path / "wiki/entities/paper-roz.md"
    root = tmp_path / "sources"
    (root / "papers").mkdir(parents=True)
    (root / "papers/roz.md").write_text(
        "- **作者：** Hongfeng Ai（独立研究者）、Bo Ai、Ai Wei、"
        "Physical AI、Generalist AI、Open Ai、Squirrel Ai Learning、AI Team\n",
        encoding="utf-8",
    )
    meta = {"original": "../../sources/papers/roz.md"}
    expected = ["Hongfeng Ai", "Bo Ai", "Ai Wei"]
    assert node_authors(page, "", meta, root) == expected
    assert node_authors(
        page,
        "",
        {
            **meta,
            "authors": [
                *expected,
                "Physical AI",
                "Generalist AI",
                "Open Ai",
                "Squirrel Ai Learning",
                "AI Team",
                "ai research",
                "Ai",
            ],
        },
        root,
    ) == expected
    # Use real production grouping and assert the sourced name reaches the leaderboard.
    nodes = [{"id": "roz", "_authors": [expected[0]]}]
    assert graph._group_hubs(nodes, {"roz": 3}, "_authors")[0]["label"] == "Hongfeng Ai"
