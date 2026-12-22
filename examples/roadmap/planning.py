"""N2: plan and track a horizontal XY arm through narrow passages, using only Python."""

import argparse
import csv
import heapq
import json
import math
import random
from itertools import pairwise, product
from pathlib import Path
from time import perf_counter

Point = tuple[float, float]
Scene = tuple[float, ...]  # y coordinates of obstacle centres on x = 0.50 m
START, WAIT, GOAL = (0.10, 0.20), (0.25, 0.20), (0.90, 0.20)
OPEN = (0.0, 0.4, 0.8)
REROUTE = OPEN + (0.2,)
BLOCKED = REROUTE + (0.6,)
RADIUS = 0.145 + 0.04  # obstacle + disk tool, m
MARGIN = 0.004
DT, V_MAX, A_MAX = 0.02, 0.35, 1.8
MASS, PULLEY, TAU_MAX = 2.0, 0.02, 0.06  # kg per axis, m, N m
BUDGET = 500


def clearance(a: Point, b: Point, scene: Scene) -> float:
    """Minimum signed tool clearance along a whole edge, including a zero-length edge."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy

    def gap(y: float) -> float:
        u = ((0.5 - a[0]) * dx + (y - a[1]) * dy) / length2 if length2 else 0
        u = min(1.0, max(0.0, u))
        return math.hypot(a[0] + u * dx - 0.5, a[1] + u * dy - y) - RADIUS

    return min(gap(y) for y in scene)


def clear(a: Point, b: Point, scene: Scene) -> bool:
    return (
        all(0 <= x <= 1 and 0 <= y <= 0.8 for x, y in (a, b)) and clearance(a, b, scene) >= MARGIN
    )


def trace(parent: dict, child: Point) -> list[Point]:
    path = [child]
    while child in parent:
        child = parent[child]
        path.append(child)
    return path[::-1]


def astar(start: Point, scene: Scene) -> list[Point]:
    """8-connected 5 cm grid. Check the connector from the measured start too."""
    root = tuple(round(x * 20) / 20 for x in start)
    if not clear(start, root, scene):
        return []
    cost, parent = {root: 0.0}, {}
    queue = [(math.dist(root, GOAL), 0.0, root)]
    expanded = 0
    while queue and expanded < BUDGET:
        _, g, a = heapq.heappop(queue)
        if g > cost[a]:
            continue
        expanded += 1
        if a == GOAL:
            return ([] if start == root else [start]) + trace(parent, a)
        for dx, dy in product((-1, 0, 1), repeat=2):
            b = ((round(a[0] * 20) + dx) / 20, (round(a[1] * 20) + dy) / 20)
            candidate = g + math.dist(a, b)
            if candidate < cost.get(b, math.inf) and clear(a, b, scene):
                cost[b], parent[b] = candidate, a
                heapq.heappush(queue, (candidate + math.dist(b, GOAL), candidate, b))
    return []


def rrt(start: Point, scene: Scene, seed: int) -> list[Point]:
    """Single tree with a 10% goal bias and a bounded extension per draw."""
    rng = random.Random(seed)
    vertices, parent = [start], {}
    for _ in range(BUDGET):
        q = GOAL if rng.random() < 0.1 else (rng.random(), 0.8 * rng.random())
        a = min(vertices, key=lambda p: math.dist(p, q))
        distance = math.dist(a, q)
        if not distance:
            continue
        u = min(1.0, 0.08 / distance)
        b = (a[0] + u * (q[0] - a[0]), a[1] + u * (q[1] - a[1]))
        if not clear(a, b, scene):
            continue
        vertices.append(b)
        parent[b] = a
        if math.dist(b, GOAL) <= 0.08 and clear(b, GOAL, scene):
            return trace(parent, b) + ([GOAL] if b != GOAL else [])
    return []


def shortcut(path: list[Point], scene: Scene) -> list[Point]:
    """Remove a bend only if the replacement segment is certified clear."""
    if not path:
        return []
    result, i = [path[0]], 0
    while i < len(path) - 1:
        i = next(j for j in range(len(path) - 1, i, -1) if clear(path[i], path[j], scene))
        result.append(path[i])
    return result


def timed_path(path: list[Point], scale: float = 1.0):
    """Rest-to-rest quintics. Check analytic peak limits before tracking any segment."""
    if not path or not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected a nonempty path and a positive finite time scale")
    segments = []
    for a, b in pairwise(path):
        d = max(abs(b[i] - a[i]) for i in (0, 1))
        speed_time = 1.875 * d / V_MAX
        accel_time = math.sqrt(10 / math.sqrt(3) * d / min(A_MAX, TAU_MAX / (MASS * PULLEY)))
        ticks = max(1, math.ceil(scale * max(speed_time, accel_time) / DT))
        # At an exact tick boundary, rounding can put the recomputed peak just above
        # its limit. Add one tick for automatic timing, but never repair a speed-up.
        for attempt in range(2):
            duration = ticks * DT
            accel = 10 / math.sqrt(3) * d / duration**2
            if (
                1.875 * d / duration <= V_MAX
                and accel <= A_MAX
                and MASS * accel * PULLEY <= TAU_MAX
            ):
                break
            if scale < 1 or attempt:
                raise ValueError("infeasible timing")
            ticks += 1
        segments.append((a, b, ticks))
    yield path[0], (0.0, 0.0)
    for a, b, ticks in segments:
        for k in range(1, ticks + 1):
            u = k / ticks
            s = u**3 * (10 - 15 * u + 6 * u**2)
            ds = 30 * u**2 * (1 - u) ** 2 / (ticks * DT)
            yield (
                tuple(x + (y - x) * s for x, y in zip(a, b)),
                tuple((y - x) * ds for x, y in zip(a, b)),
            )
    for _ in range(50):
        yield path[-1], (0.0, 0.0)


def track(path: list[Point], scene: Scene, initial_v: Point = (0.0, 0.0)) -> list[dict]:
    """Preview a saturated PD tracker. The two independent slides have no gravity load."""
    q, velocity = path[0], list(initial_v)
    rows = []
    for k, (ref, speed) in enumerate(timed_path(path)):
        previous = q
        peak_torque = 0.0
        if k:
            for i in (0, 1):
                a = 100 * (ref[i] - q[i]) + 20 * (speed[i] - velocity[i])
                limit = min(A_MAX, TAU_MAX / (MASS * PULLEY))
                v = velocity[i] + DT * min(limit, max(-limit, a))
                v = min(V_MAX, max(-V_MAX, v))
                peak_torque = max(peak_torque, MASS * PULLEY * abs(v - velocity[i]) / DT)
                velocity[i] = v
            q = (q[0] + DT * velocity[0], q[1] + DT * velocity[1])
        rows.append(
            dict(
                t_s=k * DT,
                x_ref_m=ref[0],
                y_ref_m=ref[1],
                x_m=q[0],
                y_m=q[1],
                vx_m_s=velocity[0],
                vy_m_s=velocity[1],
                peak_axis_torque_nm=peak_torque,
                error_m=math.dist(q, ref),
                speed_m_s=math.hypot(*velocity),
                clearance_m=clearance(previous, q, scene),
            )
        )
    return rows


def accepted(rows: list[dict]) -> bool:
    return (
        all(
            r["clearance_m"] >= MARGIN and 0 <= r["x_m"] <= 1 and 0 <= r["y_m"] <= 0.8 for r in rows
        )
        and rows[-1]["error_m"] <= 0.001
        and rows[-1]["speed_m_s"] <= 0.001
    )


def benchmark() -> dict:
    results = []
    for seed in [None, *range(10)]:
        start = perf_counter()
        path = astar(WAIT, REROUTE) if seed is None else rrt(WAIT, REROUTE, seed)
        elapsed_ms = (perf_counter() - start) * 1000
        variants = (
            [("astar", path)]
            if seed is None
            else [("rrt", path), ("rrt_shortcut", shortcut(path, REROUTE))]
        )
        for method, candidate in variants:
            record = dict(method=method, seed=seed, first_solution_ms=elapsed_ms if path else None)
            if candidate:
                rows = track(candidate, REROUTE)
                record.update(
                    status="ready" if accepted(rows) else "tracking_rejected",
                    duration_s=rows[-1]["t_s"],
                    min_clearance_m=min(r["clearance_m"] for r in rows),
                    rmse_m=math.sqrt(sum(r["error_m"] ** 2 for r in rows) / len(rows)),
                )
            else:
                record["status"] = "no_path"
            results.append(record)
    summary = {}
    for method in ("astar", "rrt", "rrt_shortcut"):
        group = [r for r in results if r["method"] == method]
        found = [r for r in group if r["status"] != "no_path"]
        rejected = sum(r["status"] == "tracking_rejected" for r in found)
        summary[method] = dict(
            attempts=len(group),
            found=len(found),
            rejected_given_path=rejected / len(found) if found else None,
        )
    return dict(budget=BUDGET, summary=summary, runs=results)


def execute(scene: Scene) -> tuple[list[dict], dict]:
    """An obstacle enters at a scheduled stop. The arm waits there while replanning."""
    rows = track([START, WAIT], OPEN)
    if not accepted(rows):
        raise RuntimeError("unverified checkpoint")
    stopped = (rows[-1]["x_m"], rows[-1]["y_m"])
    velocity = (rows[-1]["vx_m_s"], rows[-1]["vy_m_s"])
    offset = rows[-1]["t_s"]
    # The last recorded edge still belongs to OPEN. Check the new scene at the
    # same instant and preview one second of holding with the actual residual speed.
    hold_preview = track([stopped], scene, velocity)
    can_hold = accepted(hold_preview)
    replan = can_hold and not clear(stopped, GOAL, scene)
    if can_hold:
        path = shortcut(astar(stopped, scene), scene) if replan else [stopped, GOAL]
        status, reason = "hold", "no_path"
    else:
        path = []
        status, reason = "unsafe", "checkpoint_unsafe"
    if path:
        preview = track(path, scene, velocity)
        if accepted(preview):
            status, reason = "ready", "settled"
            for row in preview[1:]:
                row["t_s"] += offset
                rows.append(row)
        else:
            reason = "tracking_rejected"
    return rows, dict(
        status=status,
        reason=reason,
        replanned=replan,
        frame="base",
        update_s=offset,
        update_clearance_m=hold_preview[0]["clearance_m"],
        hold_min_clearance_m=min(r["clearance_m"] for r in hold_preview),
        can_hold=can_hold,
        final_xy_m=[rows[-1]["x_m"], rows[-1]["y_m"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n2"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    handoff = {}
    with (out / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        for scenario, scene in (("open", OPEN), ("reroute", REROUTE), ("blocked", BLOCKED)):
            rows, handoff[scenario] = execute(scene)
            if scenario == "open":
                writer = csv.DictWriter(stream, fieldnames=["scenario", *rows[0]])
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(scenario=scenario, **row))
            print(scenario, handoff[scenario]["status"], handoff[scenario]["reason"])
    for filename, data in (("handoff", handoff), ("benchmark", benchmark())):
        (out / f"{filename}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
