"""Curriculum entry conditions, executable CPU examples and failure replay."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.roadmap import run, walk
from examples.roadmap.manipulation import GOAL_RADIUS, GOAL_X, run_task

ROOT = Path(__file__).resolve().parents[1]


def test_three_paths_and_full_project():
    text = (ROOT / "roadmap/motion-control.md").read_text(encoding="utf-8")
    # Read the published prerequisites. Each group must have at least one satisfied option.
    requirements = {}
    for line in text.splitlines():
        if not line.startswith("| [M") or "](#module-m" not in line:
            continue
        name, prereq = (cell.strip() for cell in line.split("|")[1:3])
        key = name[1:4]
        assert key not in requirements
        assert f"(#module-{key.lower()})" in name
        assert text.count(f'<a id="module-{key.lower()}"></a>') == 1
        requirements[key] = (
            []
            if prereq == "无"
            else [
                {term.strip() for term in part.strip("（） ").split("或")}
                for part in prereq.split("＋")
            ]
        )

    def can_start(key, done):
        return all(options & done for options in requirements[key])

    # A topological traversal also rejects unknown or circular prerequisites.
    done = set()
    for n in range(13):
        key = f"M{n:02}"
        for options in requirements[key]:
            assert options <= (done | {"已有基线"})
        assert can_start(key, done)
        done.add(key)
    assert set(requirements) == done
    for path in (
        "M00 M01 M02 M03 M04 M05 M08",
        "M00 M01 M06 M02 M04 M07 M03 M08",
    ):
        done = set()
        for key in path.split():
            assert can_start(key, done)
            done.add(key)
        assert not can_start("M12", done)
    assert can_start("M08", {"M03", "M04", "已有基线"})
    for branch in ("M05", "M07", "已有基线"):
        assert not can_start("M08", {"M04", branch})
        assert not can_start("M08", {"M03", branch})
    assert not can_start("M08", {"M03", "M04"})
    for missing in ("M05", "M07", "M08", "M09", "M10", "M11"):
        assert not can_start("M12", (set(requirements) | {"已有基线"}) - {missing})


def test_contact_schedule_and_paired_observations():
    assert not set(walk.TEST) & (set(walk.PILOT) | set(walk.TRAIN))
    assert not set(walk.PILOT) & set(walk.TRAIN)
    bc = walk.fit_bc()
    ppo = walk.fit_ppo(bc)
    assert (ppo.position, ppo.velocity) != (bc.position, bc.velocity)
    nominal = walk.simulate(walk.FEEDBACK, 10, "nominal")
    assert nominal[55]["right_z_m"] == pytest.approx(0.04)
    assert nominal[70]["right_x_m"] == pytest.approx(0.12)
    assert [
        r["support"]
        for i, r in enumerate(nominal)
        if i == 0 or nominal[i - 1]["support"] != r["support"]
    ] == ["LR", "L", "LR", "R", "LR", "L", "LR"]
    for policy in (walk.FEEDBACK, bc, ppo):
        rows, report = run.evaluate(policy, 10, "nominal")
        assert rows[0]["x_m"] == nominal[0]["x_m"]
        assert rows[0]["vx_m_s"] == nominal[0]["vx_m_s"]
        assert [r["push_m_s"] for r in rows] == [r["push_m_s"] for r in nominal]
        assert report["passed"] and len(rows) == walk.STEPS + 1
        assert report["max_slip_m"] == 0 and report["max_residual_m"] == 0
        for r in rows[:-1]:
            contacts = [r[f"{name}_x_m"] for name in ("left", "right") if r[f"{name}_z_m"] == 0]
            assert min(contacts) - walk.HALF_FOOT <= r["zmp_m"] <= max(contacts) + walk.HALF_FOOT
        repaired = walk.simulate(policy, 10, "repaired")
        assert [r["x_m"] for r in rows] == [r["x_m"] for r in repaired]


def test_early_stop_keeps_last_state_but_does_not_count_an_extra_action():
    rows, report = run.evaluate(walk.FEEDBACK, 13, "delayed")
    assert not report["passed"] and report["status"] == "fall_proxy"
    assert report["first_stale_s"] == 1.0
    assert report["duration_s"] < walk.DT * walk.STEPS
    assert rows[-1]["zmp_m"] is None
    assert report["max_projection_m"] == max(r["projection_m"] for r in rows[:-1])
    assert run.paired_interval([0.5, 1, -0.5, 0]) == [-0.25, 0.75]


def test_release_and_retry_are_checked_against_object_state():
    for command, label in (("把红色物体放入目标区", "red"), ("把蓝色物体放入目标区", "blue")):
        result = run_task([0.24], command=command, fault="misplace")
        checks = [e for e in result["events"] if e["event"] == "verify"]
        assert [e["placed"] for e in checks] == [False, True]
        assert result["success"] and result["retries"] == 1
        obj = result["objects"][result["target_id"]]
        assert obj["color"] == label and abs(obj["position"][0] - GOAL_X) <= GOAL_RADIUS
        assert not result["closed"] and result["holding"] is None
    failed = run_task([0.24], fault="always")
    assert not failed["success"] and failed["reason"] == "retry_exhausted"
    assert failed["retries"] == 1 and failed["events"][-1]["request_takeover"]
    assert run_task([0.24], objects=[("red", 0.35), ("red", 0.4)])["reason"] == "ambiguous_target"
    assert run_task([0.24], objects=[("red", 1.0)])["reason"] == "unreachable"
    assert run_task([0.0])["reason"] == "not_at_table"
    assert run_task([0.1] * 6 + [0.24])["reason"] == "not_settled"


def test_cli_batch_then_isolated_replay(tmp_path):
    # Start without third-party site packages.
    cli = [sys.executable, "-E", "-S", str(ROOT / "examples/roadmap/run.py")]
    batch = tmp_path / "batch"
    subprocess.run([*cli, "--out", str(batch)], cwd=tmp_path, check=True)
    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 45
    assert len(summary["comparisons"]) == 9
    assert all(r["passed"] == (r["condition"] != "delayed") for r in summary["runs"])
    tasks = json.loads((batch / "tasks.json").read_text(encoding="utf-8"))
    assert len(tasks) == 10 and sum(t["success"] for t in tasks) == 8
    assert {t["mode"] for t in tasks} == {"fixed", "mobile"}
    # Only the manifest is supplied. Running from another cwd must not rely on the batch logs.
    replay = tmp_path / "independent"
    replay.mkdir()
    manifest = replay / "failure.json"
    manifest.write_bytes((batch / "failure.json").read_bytes())
    subprocess.run([*cli, "--replay", manifest, "--out", "."], cwd=replay, check=True)
    failed, fixed = json.loads((replay / "replay.json").read_text(encoding="utf-8"))
    assert not failed["passed"] and fixed["passed"]
    with (replay / "replay.csv").open(encoding="utf-8") as handle:
        assert {r["condition"] for r in csv.DictReader(handle)} == {"delayed", "repaired"}
    altered = json.loads(manifest.read_text(encoding="utf-8"))
    altered["expected"]["com_rmse_m"] = 0
    manifest.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError, match="com_rmse_m"):
        run.replay(manifest, replay)
