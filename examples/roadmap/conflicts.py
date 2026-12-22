"""D13. Two synchronous robots on a corridor with a single passing bay."""

import argparse
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

Pair = tuple[str, str]
NEIGHBORS = {"L": ("C",), "C": ("L", "R", "S"), "R": ("C",), "S": ("C",)}


@dataclass(frozen=True)
class Task:
    start: Pair
    goal: Pair
    hold_b_at: int | None = None  # Known to the dispatch guard, not the planner.


CASES = {
    "follow": Task(("L", "C"), ("C", "R")),
    "delay": Task(("L", "C"), ("C", "R"), hold_b_at=1),
    "vertex": Task(("L", "R"), ("R", "L")),
    "swap": Task(("C", "R"), ("R", "L")),
}


def conflict(before: Pair, after: Pair) -> str | None:
    if after[0] == after[1]:
        return "vertex"
    if after == before[::-1]:
        return "swap"
    return None


def shortest(current: str, goal: str) -> str:
    """Next hop on this star graph, ignoring the other robot."""
    return goal if current == goal or current == "C" else "C"


def joint_step(start: Pair, goal: Pair) -> Pair | None:
    """First step of a shortest joint plan. Robots stay parked at their goals."""
    queue = deque([(start, start)])
    seen = {start}
    while queue:
        state, first = queue.popleft()
        if state == goal:
            return first
        options = [
            (node,) if node == target else (*NEIGHBORS[node], node)
            for node, target in zip(state, goal)
        ]
        for move in product(*options):
            if move not in seen and not conflict(state, move):
                seen.add(move)
                queue.append((move, move if state == start else first))
    return None


def simulate(task: Task, policy: str, ticks: int) -> dict:
    if ticks < 1 or policy not in ("independent", "joint"):
        raise ValueError("expected a positive budget and a known policy")
    for pair in (task.start, task.goal):
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= NEIGHBORS.keys():
            raise ValueError("expected two distinct nodes")
    state, goal = task.start, task.goal
    trace = []
    status = "finished" if state == goal else "timeout"
    for tick in range(1, ticks + 1):
        if state == goal:
            break
        if policy == "independent":
            plan = (shortest(state[0], goal[0]), shortest(state[1], goal[1]))
        else:
            plan = joint_step(state, goal)
            if plan is None:
                status = "no_path"
                break
        candidate = (plan[0], state[1]) if tick == task.hold_b_at else plan
        veto = conflict(state, candidate)
        after = state if veto else candidate
        trace.append(
            dict(tick=tick, before=state, plan=plan, candidate=candidate, veto=veto, after=after)
        )
        state = after
        if state == goal:
            status = "finished"
            break
        # A deterministic veto with no remaining disturbances repeats forever.
        if veto and tick > (task.hold_b_at or 0):
            status = "deadlock"
            break
    arrived = sum(a == b for a, b in zip(state, goal))
    return dict(status=status, arrived=arrived, ticks=len(trace), trace=trace)


def evaluate(ticks: int) -> dict:
    results = {}
    for policy in ("independent", "joint"):
        runs = {name: simulate(task, policy, ticks) for name, task in CASES.items()}
        counts = Counter(r["status"] for r in runs.values())
        results[policy] = dict(
            arrival_rate=sum(r["arrived"] for r in runs.values()) / (2 * len(runs)),
            completion_rate=counts["finished"] / len(runs),
            deadlocks=counts["deadlock"],
            timeouts=counts["timeout"],
            no_path=counts["no_path"],
            runs=runs,
        )
    return dict(
        neighbors=NEIGHBORS,
        tick_limit=ticks,
        cases={name: asdict(task) for name, task in CASES.items()},
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/d13"))
    parser.add_argument("--ticks", type=int, default=6)
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    report = evaluate(args.ticks)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "results.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(dest)
