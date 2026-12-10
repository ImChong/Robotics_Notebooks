"""Tests for lint_wiki._build_link_index."""

from __future__ import annotations

from pathlib import Path

import lint_wiki as lw


def test_build_link_index_records_inbound(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    a = wiki / "a.md"
    b = wiki / "b.md"
    a.write_text("Link [b](b.md).\n", encoding="utf-8")
    b.write_text("No backlink\n", encoding="utf-8")
    pages = [a, b]
    page_set = {p.resolve() for p in pages}
    inbound, broken = lw._build_link_index(pages, page_set)
    assert not broken
    br = b.resolve()
    assert br in inbound
    assert a.resolve() in inbound[br]


def test_build_link_index_reports_broken_relative_to_repo_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    page = wiki / "a.md"
    page.write_text("[ghost](missing.md)\n", encoding="utf-8")
    pages = [page]
    page_set = {page.resolve()}
    _inbound, broken = lw._build_link_index(pages, page_set)
    assert len(broken) == 1
    broken_paths = next(iter(broken.values()))
    assert len(broken_paths) == 1
    assert broken_paths[0].replace("\\", "/") == "wiki/missing.md"


def test_build_link_index_no_broken_when_target_exists_but_outside_page_set(
    tmp_path: Path, monkeypatch
) -> None:
    """链接指向磁盘上存在的 .md，但该页未纳入本次 page_set 时，不计入断链。"""
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    a = wiki / "a.md"
    c = wiki / "c.md"
    a.write_text("See [c](c.md).\n", encoding="utf-8")
    c.write_text("not in lint page list\n", encoding="utf-8")
    pages = [a]
    page_set = {a.resolve()}
    _inbound, broken = lw._build_link_index(pages, page_set)
    assert not broken


def test_exported_reference_index_supplies_real_inbound(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    repo = tmp_path / "wiki/entities/project.md"
    index = tmp_path / "references/repos/index.md"
    repo.parent.mkdir(parents=True)
    index.parent.mkdir(parents=True)
    repo.write_text("# Project\n")
    index.write_text("[Project](../../wiki/entities/project.md)\n")
    inbound, broken = lw._build_link_index([repo], {repo.resolve()})
    assert inbound[repo.resolve()] == [index.resolve()]
    assert not broken


def test_repository_owner_requires_exact_upstream_owner() -> None:
    template = "---\nrepository_owner: {}\ncode: https://github.com/Example/Robot\n---\n"
    assert lw._has_repository_owner(template.format("example"))
    assert not lw._has_repository_owner(template.format("Another"))
    assert not lw._has_repository_owner(
        template.format("example").replace("github.com", "example.org")
    )
    assert not lw._has_repository_owner("No attribution")
