"""Check the published D34 exercise with a valid and a deliberately leaked split."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from examples.roadmap import splits


def test_demo_and_cli(tmp_path):
    cli = [sys.executable, "-E", "-S", str(Path(splits.__file__))]
    subprocess.run([*cli, "--demo", tmp_path], check=True)
    manifest = tmp_path / "manifest.csv"
    assert splits.check(manifest, splits.GROUPS) == {"train": 1, "val": 1, "test": 1}
    assert len(manifest.read_text().splitlines()) == 10
    result = subprocess.run([*cli, tmp_path / "leak.csv"], text=True, capture_output=True)
    assert result.returncode != 0
    assert "run-0-a" in result.stderr and "run-0/train" in result.stderr


def sample_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(splits.FIELDS)
        writer.writerows([*r, "room", "object"] for r in rows)
    return path


def test_nested_and_out_of_order_sources(tmp_path):
    records = [
        ["crop", "aug", "root", "train"],
        ["aug", "root", "root", "train"],
        ["root", "", "root", "train"],
        ["new", "", "new", "val"],
    ]
    path = sample_file(tmp_path / "samples.csv", records)
    assert splits.check(path) == {"train": 1, "val": 1}
    for field in splits.GROUPS:
        with pytest.raises(ValueError, match=field):
            splits.check(path, [field])
    records[0][2:] = ["new", "val"]
    with pytest.raises(ValueError, match="root/train"):
        splits.check(sample_file(path, records))


def test_frozen_source_mapping_detects_a_whole_group_move_or_removal(tmp_path):
    splits.demo(tmp_path)
    path = tmp_path / "manifest.csv"
    frozen = tmp_path / "frozen.json"
    assert splits.check(path, splits.GROUPS, frozen)["train"] == 1
    original = path.read_text()
    changed = original.replace(",train,", ",tmp,").replace(",test,", ",train,")
    path.write_text(changed.replace(",tmp,", ",test,"))
    assert splits.check(path, splits.GROUPS)["train"] == 1
    with pytest.raises(ValueError, match="run-0 冻结在 train"):
        splits.check(path, frozen=frozen)
    path.write_text("\n".join(original.splitlines()[:-3]))
    with pytest.raises(ValueError, match="run-2"):
        splits.check(path, frozen=frozen)


@pytest.mark.parametrize(
    "rows,reason",
    [
        ([], "为空"),
        ([["a", "b", "a", "test"]], "缺少父"),
        ([["a", "b", "a", "test"], ["b", "a", "a", "test"]], "成环"),
        ([["a", "", "a", "test"]] * 2, "编号重复"),
        ([["a", "", "a", "unknown"]], "集合无效"),
        ([["a", "", "other", "test"]], "实际来源"),
    ],
)
def test_invalid_manifests(tmp_path, rows, reason):
    with pytest.raises(ValueError, match=reason):
        splits.check(sample_file(tmp_path / "x.csv", rows))
