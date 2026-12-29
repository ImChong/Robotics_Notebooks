from pathlib import Path

import pytest
import sync_rl_sim2sim_demo_links as sync

ENTRY = {
    "id": "g1-tracking-latest",
    "title": "G1 Tracking",
    "label": "G1 Tracking",
    "url": "https://imchong.github.io/Robot_Learning_Sim2Sim_Online/",
}
CURRENT = sync.link_line(ENTRY)
LEGACY = sync.link_line({**ENTRY, "url": sync.LEGACY_URL})


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(sync, "ROOT", tmp_path)
    return tmp_path / "page.md"


def test_migrate_exact_legacy_bullet_and_keep_prose(page: Path) -> None:
    original = f"正文 [旧地址]({sync.LEGACY_URL})\n\n## 推荐继续阅读\n\n{LEGACY}\n"
    page.write_text(original, encoding="utf-8")
    assert sync.inject_link(page.name, CURRENT, ENTRY, dry_run=True)
    assert page.read_text(encoding="utf-8") == original
    assert sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)
    expected = original.replace(LEGACY, CURRENT)
    assert page.read_text(encoding="utf-8") == expected
    assert not sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)
    assert page.read_text(encoding="utf-8") == expected


def test_existing_canonical_bullet_removes_legacy_duplicate(page: Path) -> None:
    page.write_text(f"{LEGACY}\n{CURRENT}\n{LEGACY}\n", encoding="utf-8")
    assert sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)
    assert page.read_text(encoding="utf-8") == f"{CURRENT}\n"
    assert not sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)


def test_unrelated_site_mention_does_not_suppress_missing_bullet(page: Path) -> None:
    page.write_text(f"G1 Tracking\n\n[历史链接]({sync.LEGACY_URL})\n", encoding="utf-8")
    assert sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)
    assert page.read_text(encoding="utf-8").count(CURRENT) == 1
    assert not sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)


def test_current_exact_bullet_is_no_op(page: Path) -> None:
    original = f"## 参考来源\n\n{CURRENT}\n"
    page.write_text(original, encoding="utf-8")
    assert not sync.inject_link(page.name, CURRENT, ENTRY, dry_run=True)
    assert not sync.inject_link(page.name, CURRENT, ENTRY, dry_run=False)
    assert page.read_text(encoding="utf-8") == original
