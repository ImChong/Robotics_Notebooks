"""N2 geometric safety, trajectory checks and downstream handoff."""

import csv
import json
import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from examples.roadmap import planning as p


def test_clearance_covers_edges_and_joint_limits():
    assert p.clear(p.WAIT, p.WAIT, p.REROUTE)
    assert p.clear(p.GOAL, p.GOAL, p.REROUTE)
    assert not p.clear(p.WAIT, p.GOAL, p.REROUTE)
    assert p.clearance(p.WAIT, p.GOAL, p.OPEN) == pytest.approx(0.015)
    assert not p.clear((-0.01, 0.2), p.WAIT, p.OPEN)
    assert not p.astar(p.WAIT, p.BLOCKED)


def test_quintic_limits_and_fast_rejection():
    path = [p.WAIT, p.GOAL]
    with pytest.raises(ValueError, match="infeasible timing"):
        list(p.timed_path(path, scale=0.5))
    samples = list(p.timed_path(path))
    assert samples[0] == (p.WAIT, (0, 0))
    assert samples[-1] == (p.GOAL, (0, 0))
    for (_, old), (_, velocity) in pairwise(samples):
        for x, y in zip(old, velocity):
            accel = abs(y - x) / p.DT
            assert abs(y) <= p.V_MAX and accel <= p.A_MAX
            assert p.MASS * accel * p.PULLEY <= p.TAU_MAX


@pytest.mark.parametrize(
    "distance,ticks",
    [
        (0.1344, 36),  # Peak speed is exactly 0.35 m/s in real arithmetic.
        (0.25 * 1.5 * math.sqrt(3) / 10, 25),  # Peak torque is exactly 0.06 N m.
    ],
)
def test_timing_roundoff_does_not_reject_feasible_segments(distance, ticks):
    path = [(0.0, 0.0), (distance, 0.0)]
    samples = list(p.timed_path(path))
    # At most one extra tick, then the existing one-second settling interval.
    duration_ticks = len(samples) - 1 - round(1 / p.DT)
    assert ticks <= duration_ticks <= ticks + 1
    duration = duration_ticks * p.DT
    assert 1.875 * distance / duration <= p.V_MAX
    assert p.MASS * (10 / math.sqrt(3) * distance / duration**2) * p.PULLEY <= p.TAU_MAX
    with pytest.raises(ValueError, match="infeasible timing"):
        next(p.timed_path(path, scale=0.9))


def test_shorter_path_can_fail_tracking():
    path = p.rrt(p.WAIT, p.REROUTE, 5)
    assert path == p.rrt(p.WAIT, p.REROUTE, 5)
    reduced = p.shortcut(path, p.REROUTE)
    for route in (path, reduced):
        assert route[0] == p.WAIT and route[-1] == p.GOAL
        assert all(p.clear(a, b, p.REROUTE) for a, b in pairwise(route))
    assert len(reduced) < len(path)
    assert p.accepted(p.track(path, p.REROUTE))
    assert not p.accepted(p.track(reduced, p.REROUTE))


def test_scene_change_does_not_reset_state_or_follow_obsolete_route():
    before, _ = p.execute(p.OPEN)
    reroute, ready = p.execute(p.REROUTE)
    stopped, hold = p.execute(p.BLOCKED)
    assert ready["replanned"] and ready["status"] == "ready"
    assert hold["replanned"] and hold["status"] == "hold" and hold["reason"] == "no_path"
    assert before[: len(stopped)] == stopped == reroute[: len(stopped)]
    assert stopped[-1]["t_s"] == hold["update_s"]
    assert math.dist(hold["final_xy_m"], p.WAIT) <= 0.001
    checkpoint = tuple(hold["final_xy_m"])
    assert hold["can_hold"] and ready["can_hold"]
    assert hold["update_clearance_m"] == pytest.approx(
        p.clearance(checkpoint, checkpoint, p.BLOCKED)
    )
    assert p.MARGIN <= hold["hold_min_clearance_m"] <= hold["update_clearance_m"]
    assert hold["update_clearance_m"] < stopped[-1]["clearance_m"]
    assert max(r["y_m"] for r in reroute) > 0.58
    for a, b in pairwise(reroute):
        assert b["t_s"] - a["t_s"] == pytest.approx(p.DT)
        assert b["clearance_m"] >= p.MARGIN
        assert b["peak_axis_torque_nm"] <= p.TAU_MAX + 1e-10
        for axis in ("x", "y"):
            velocity = b[f"v{axis}_m_s"]
            assert abs(velocity) <= p.V_MAX
            assert b[axis + "_m"] - a[axis + "_m"] == pytest.approx(p.DT * velocity)


def test_new_obstacle_can_make_the_stop_itself_unsafe(monkeypatch):
    monkeypatch.setattr(p, "WAIT", (0.32, 0.20))
    rows, decision = p.execute(p.REROUTE)
    assert rows[-1]["clearance_m"] >= p.MARGIN
    assert rows[-1]["t_s"] == decision["update_s"]
    assert decision["update_clearance_m"] < 0
    assert not decision["can_hold"] and not decision["replanned"]
    assert decision["status"] == "unsafe" and decision["reason"] == "checkpoint_unsafe"


def test_cli_handoff_and_paired_comparison(tmp_path):
    script = Path(p.__file__)
    subprocess.run([sys.executable, str(script), "--out", str(tmp_path)], check=True)
    handoff = json.loads((tmp_path / "handoff.json").read_text(encoding="utf-8"))
    with (tmp_path / "trajectory.csv").open(encoding="utf-8", newline="") as source:
        end = {r["scenario"]: r for r in csv.DictReader(source)}
    assert set(handoff) == set(end) == {"open", "reroute", "blocked"}
    for scenario, row in end.items():
        assert [float(row["x_m"]), float(row["y_m"])] == handoff[scenario]["final_xy_m"]
        assert float(row["speed_m_s"]) <= 0.001
        assert handoff[scenario]["can_hold"]
    assert not handoff["open"]["replanned"]
    assert math.dist(handoff["reroute"]["final_xy_m"], p.GOAL) <= 0.001
    log = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert log["summary"]["rrt"]["attempts"] == 10
    paired = {(r["method"], r["seed"]): r for r in log["runs"]}
    for seed in range(10):
        assert (
            paired["rrt", seed]["first_solution_ms"]
            == paired["rrt_shortcut", seed]["first_solution_ms"]
        )
