"""D13. Check the move that actually executes, including the delayed departure."""

import json
import subprocess
import sys
from itertools import permutations, product
from pathlib import Path

import pytest

from examples.roadmap import conflicts as lab


@pytest.mark.parametrize("name", ["vertex", "swap"])
def test_waiting_can_deadlock_but_the_bay_is_available(name):
    task = lab.CASES[name]
    baseline = lab.simulate(task, "independent", 6)
    assert baseline["status"] == "deadlock"
    assert baseline["trace"][0]["veto"] == name
    assert baseline["trace"][0]["after"] == task.start
    joint = lab.simulate(task, "joint", 6)
    assert joint["status"] == "finished"
    assert joint["ticks"] == {"vertex": 4, "swap": 3}[name]
    assert any("S" in step["after"] for step in joint["trace"])


@pytest.mark.parametrize("policy", ["independent", "joint"])
def test_recheck_plans_if_b_cannot_leave(policy):
    assert lab.simulate(lab.CASES["follow"], policy, 1)["status"] == "finished"
    delayed = lab.simulate(lab.CASES["delay"], policy, 2)
    first, second = delayed["trace"]
    assert first["plan"] == ("C", "R")
    assert first["candidate"] == ("C", "C")
    assert first["veto"] == "vertex"
    assert first["after"] == second["before"] == ("L", "C")
    assert second["after"] == ("C", "R")
    assert delayed["status"] == "finished"
    assert lab.simulate(lab.CASES["delay"], policy, 1)["status"] == "timeout"


def test_parked_robot_can_block_a_route_forever():
    task = lab.Task(("L", "C"), ("R", "C"))
    run = lab.simulate(task, "joint", 6)
    assert run["status"] == "no_path"
    assert run["ticks"] == 0
    assert run["arrived"] == 1


def test_every_executed_move_on_this_graph():
    pairs = list(permutations(lab.NEIGHBORS, 2))
    for start, goal, policy, hold in product(pairs, pairs, ("independent", "joint"), (None, 1, 2)):
        run = lab.simulate(lab.Task(start, goal, hold), policy, 12)
        state = start
        for step in run["trace"]:
            after = step["after"]
            assert step["before"] == state
            assert after[0] != after[1] and after != state[::-1]
            for a, b, target in zip(state, after, goal):
                assert b == a or (a != target and b in lab.NEIGHBORS[a])
            if step["tick"] == hold:
                assert after[1] == state[1]
            state = after
        assert (run["status"] == "finished") == (state == goal)


def test_distinguish_robot_arrivals_from_team_completion():
    joint = lab.evaluate(3)["results"]["joint"]
    assert joint["arrival_rate"] == 7 / 8
    assert joint["completion_rate"] == 3 / 4
    assert joint["timeouts"] == 1 and joint["deadlocks"] == 0
    assert joint["runs"]["vertex"]["trace"][-1]["after"] == ("C", "L")


def test_isolated_cli(tmp_path):
    script = Path(lab.__file__).resolve()
    cmd = [sys.executable, "-I", "-S", str(script), "--out", str(tmp_path)]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    summary = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert summary["tick_limit"] == 6
    for policy, rate, deadlocks in [("independent", 0.5, 2), ("joint", 1, 0)]:
        data = summary["results"][policy]
        assert data["completion_rate"] == data["arrival_rate"] == rate
        assert data["deadlocks"] == deadlocks
        assert data["timeouts"] == data["no_path"] == 0
    assert subprocess.run(cmd + ["--ticks", "0"], capture_output=True).returncode == 2
