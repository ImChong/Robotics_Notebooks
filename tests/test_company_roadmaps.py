"""公司技术路线（company.html）：数据节点须指向站内真实页面，首页入口卡须与数据同序。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import yaml
from utils.paths import path_to_id

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((REPO_ROOT / "docs" / "company-roadmaps.json").read_text(encoding="utf-8"))


def _site_ids() -> set[str]:
    pages = list((REPO_ROOT / "wiki").rglob("*.md")) + list((REPO_ROOT / "roadmap").glob("*.md"))
    return {path_to_id(p, REPO_ROOT) for p in pages}


def test_company_keys_unique_and_lenses_known() -> None:
    keys = [c["key"] for c in DATA["companies"]]
    assert len(keys) == len(set(keys))
    for company in DATA["companies"]:
        assert company["lenses"], company["key"]
        assert set(company["lenses"]) <= set(DATA["lenses"]), company["key"]


def test_nvidia_name_matches_institution_registry_and_homepage() -> None:
    registry = json.loads((REPO_ROOT / "schema" / "institutions.json").read_text(encoding="utf-8"))
    expected = registry["registry"]["nvidia"]["label"]
    nvidia = next(c for c in DATA["companies"] if c["key"] == "nvidia")
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert nvidia["name"] == expected
    chinese, english = expected.split("（", maxsplit=1)
    link = f'href="company.html?id=nvidia">{chinese}<span class="route-en">（{english}</span></a>'
    assert link in html


def test_every_node_links_site_page_and_original() -> None:
    site_ids = _site_ids()
    assert DATA["comparison_id"] in site_ids
    for company in DATA["companies"]:
        assert company["nodes"], company["key"]
        assert company["official"].startswith("https://"), company["key"]
        for node in company["nodes"]:
            label = f"{company['key']}/{node['title']}"
            assert node["id"] in site_ids, label
            assert node["url"].startswith("https://"), label
            assert node["id"] != DATA["comparison_id"], label
            if node["date"]:
                assert re.fullmatch(r"\d{4}-\d{2}", node["date"]), label
                datetime.strptime(node["date"], "%Y-%m")
            else:
                assert node.get("date_note", "").strip(), label


def test_route_detail_pages_have_resolvable_sources_and_core_sections() -> None:
    """详情必须有可读归纳与本地溯源，避免有效 ID 指向空壳或断开的 source。"""
    pages = {path_to_id(p, REPO_ROOT): p for p in (REPO_ROOT / "wiki").rglob("*.md")}
    for node_id in {n["id"] for c in DATA["companies"] for n in c["nodes"]}:
        page = pages[node_id]
        text = page.read_text(encoding="utf-8")
        frontmatter = yaml.safe_load(text.split("---", 2)[1])
        for heading in ("## 英文缩写速查", "## 参考来源"):
            assert heading in text, str(page)
        assert frontmatter.get("sources"), str(page)
        for source in frontmatter["sources"]:
            assert (page.parent / source.split("#")[0]).is_file(), f"{page}: {source}"
        assert "本页是 **清单索引**" not in text, str(page)


def test_dated_nodes_are_chronological() -> None:
    for company in DATA["companies"]:
        dates = [n["date"] for n in company["nodes"] if n["date"]]
        assert dates == sorted(dates), company["key"]


def test_home_entry_links_match_data_order() -> None:
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    card = html[html.index('id="homeCompanyLinks"') : html.index('id="homeCompanyToggle"')]
    links = re.findall(r'<a [^>]*href="company\.html\?id=([^"]+)"([^>]*)>', card)
    assert [key for key, _ in links] == [c["key"] for c in DATA["companies"]]
    # 折叠态只露出前 8 家，其余带 data-company-extra hidden。
    assert [("hidden" in attrs) for _, attrs in links] == [i >= 8 for i in range(len(links))]


def test_home_company_toggle_count_matches_data_and_syncs_on_init() -> None:
    """折叠按钮静态数字须等于公司数；init 时也要按链接数同步，避免首屏 N、展开收起后 N+1。"""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    match = re.search(r'id="homeCompanyToggle"[^>]*>展开全部 (\d+) 家公司', html)
    assert match and int(match.group(1)) == len(DATA["companies"])
    script = (REPO_ROOT / "docs" / "main.js").read_text(encoding="utf-8")
    assert "if (companyToggle && companyLinks) {\n    setHomeCompaniesExpanded(false);" in script


def test_hero_company_count_uses_home_links_at_runtime() -> None:
    """Hero 数字属于部署统计；新增入口时不要求 PR 重写历史 HTML 数字。"""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    match = re.search(r'id="heroCompanyCount"[^>]*>(\d+)<', html)
    assert match and int(match.group(1)) > 0
    script = (REPO_ROOT / "docs" / "main.js").read_text(encoding="utf-8")
    assert "company: homeCompanyLinks.length || readHeroStatFallback(companyEl," in script


def test_companies_are_ordered_by_founding_year() -> None:
    years = [company["founded_year"] for company in DATA["companies"]]
    assert all(type(year) is int and 1900 <= year <= datetime.now().year for year in years)
    assert years == sorted(years)
    for company in DATA["companies"]:
        assert company["founded_source"].startswith("https://"), company["key"]
        assert company["founded_note"].strip(), company["key"]


def test_routes_node_keys_and_lineage_dag_are_valid() -> None:
    slug_re = re.compile(r"^[a-z0-9][a-z0-9-]*$")
    for company in DATA["companies"]:
        ckey = company["key"]
        routes = company.get("routes")
        assert isinstance(routes, list) and routes, ckey
        route_keys = [r["key"] for r in routes]
        assert len(route_keys) == len(set(route_keys)), ckey
        for r in routes:
            assert slug_re.fullmatch(r["key"]), f"{ckey}: {r['key']}"
            assert isinstance(r.get("title"), str) and r["title"].strip(), f"{ckey}: {r['key']}"

        nodes = company["nodes"]
        node_keys = [n.get("node_key", "") for n in nodes]
        assert len(node_keys) == len(set(node_keys)), ckey
        by_nk = {}
        used_routes = set()
        for node in nodes:
            nk = node.get("node_key", "")
            assert slug_re.fullmatch(nk), f"{ckey}/{node['title']}"
            rk = node.get("route", "")
            assert rk in route_keys, f"{ckey}/{nk}: {rk}"
            used_routes.add(rk)
            assert isinstance(node.get("parents"), list), f"{ckey}/{nk}"
            by_nk[nk] = node

        assert used_routes == set(route_keys), (
            f"{ckey}: unused routes {set(route_keys) - used_routes}"
        )

        indeg = {nk: len(n["parents"]) for nk, n in by_nk.items()}
        children: dict[str, list[str]] = {nk: [] for nk in by_nk}
        for nk, node in by_nk.items():
            for p in node["parents"]:
                assert p != nk, f"{ckey}/{nk}: self parent"
                assert p in by_nk, f"{ckey}/{nk}: unknown parent {p}"
                children[p].append(nk)
                if by_nk[p]["date"] and node["date"]:
                    assert by_nk[p]["date"] <= node["date"], f"{ckey}: {p} -> {nk}"

        queue = [nk for nk, deg in indeg.items() if deg == 0]
        visited = 0
        while queue:
            cur = queue.pop()
            visited += 1
            for ch in children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
        assert visited == len(nodes), f"{ckey}: cycle in parents DAG"
