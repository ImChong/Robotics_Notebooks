"""N3 software-only exercise. All times are virtual milliseconds, never device timings."""

import argparse
import csv
import json
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

PERIOD_MS = 10
BUS_MS = 1
TTL_MS = 20
# Both schedulers submit every job, including the two bursts in each block.
STEADY_MS = (5, 6, 5, 6, 5) * 20
WORK_MS = (3, 4, 6, 3, 24, 4, 3, 4, 3, 4, 6, 15, 3, 4, 3, 4, 5, 4, 3, 3) * 5


def schedule(mode: str, work: tuple[int, ...]) -> list[dict]:
    """One FIFO compute worker and an independent bus. Async reads the latest completed job."""
    if mode not in ("sync", "async") or not work or any(type(c) is not int or c < 1 for c in work):
        raise ValueError("expected sync or async and positive integer job costs in ms")
    rows = []
    ready = 0
    latest = -1
    for tick, cost in enumerate(work):
        release = tick * PERIOD_MS
        ready = max(release, ready) + cost
        if mode == "sync":
            latest = tick
            send = ready + BUS_MS
        else:
            while latest + 1 < tick and rows[latest + 1]["ready_ms"] <= release:
                latest += 1
            send = release + BUS_MS
        sensor = latest * PERIOD_MS if latest >= 0 else None
        age = send - sensor if sensor is not None else None
        rows.append(
            dict(
                mode=mode,
                tick=tick,
                release_ms=release,
                work_ms=cost,
                ready_ms=ready,
                send_ms=send,
                selected_tick=latest if latest >= 0 else None,
                sensor_ms=sensor,
                response_ms=send - release,
                age_ms=age,
                missed=send - release > PERIOD_MS,
                stale=age is not None and age >= TTL_MS,
            )
        )
    return rows


def closed_loop(mode: str, work: tuple[int, ...] = WORK_MS) -> tuple[list[dict], dict]:
    """Track 1 m with an ideal velocity actuator. Expire held commands even between sends."""
    rows = schedule(mode, work)
    commands = []
    arrivals = {row["send_ms"]: row for row in rows}
    x = u = 0.0
    expires = 0
    horizon = len(work) * PERIOD_MS
    for t in range(max(horizon, rows[-1]["send_ms"] + 1)):
        if t % PERIOD_MS == 0 and t < horizon:
            commands.append(max(-2.0, min(2.0, 3.0 * (1.0 - x))))
        if t in arrivals:
            row = arrivals[t]
            selected = row["selected_tick"]
            applied = selected is not None and not row["stale"]
            u = commands[selected] if applied else 0.0
            expires = row["sensor_ms"] + TTL_MS if applied else t
            row.update(applied=applied, x_m=round(x, 6), velocity_m_s=round(u, 6))
        if t >= expires:
            u = 0.0
        if t < horizon:
            x += u / 1000

    metrics = dict(
        jobs=len(work),
        work_ms=sum(work),
        final_error_m=round(abs(1 - x), 6),
        missed=sum(row["missed"] for row in rows),
        stale=sum(row["stale"] for row in rows),
    )
    metrics["miss_ratio"] = metrics["missed"] / len(work)
    for name in ("response_ms", "age_ms"):
        values = sorted(row[name] for row in rows if row[name] is not None)
        metrics["p99_" + name] = values[ceil(0.99 * len(values)) - 1] if values else None
        metrics["max_" + name] = values[-1] if values else None
    return rows, metrics


@dataclass
class Guard:
    """A latched toy interlock. A packet cannot grant itself authority."""

    scenario: str
    owner: str
    version: str
    armed_at: int = 0
    last_stamp: int = -1
    velocity: float = 0.0
    healthy: bool = True
    events: list[dict] = field(default_factory=list)
    clock_ms: int = field(default=0, init=False)

    def log(self, now, event, source, decision, stamp=None, packet_version=None):
        self.events.append(
            dict(
                scenario=self.scenario,
                t_ms=now,
                event=event,
                source=source,
                decision=decision,
                owner=self.owner,
                version=self.version,
                stamp_ms=stamp,
                packet_version=packet_version,
                velocity_m_s=self.velocity,
            )
        )

    def trip(self, now, reason):
        self.owner = "guard"
        self.velocity = 0.0
        self.log(now, reason, "guard", "takeover")

    def watchdog(self, now: int) -> bool:
        """Check expiry before any event. Return whether the local clock is usable."""
        if type(now) is not int or now < self.clock_ms:
            self.trip(self.clock_ms, "invalid_clock")
            return False
        self.clock_ms = now
        last = self.last_stamp if self.last_stamp >= 0 else self.armed_at
        if self.owner != "guard" and now - last >= TTL_MS:
            self.trip(now, "timeout")
        return True

    def packet(self, now, stamp, source, version, velocity):
        if not self.watchdog(now):
            return
        if type(stamp) is not int or not 0 <= stamp <= now or now - stamp >= TTL_MS:
            decision = "reject_time"
        elif source != self.owner or self.owner == "guard":
            decision = "reject_owner"
        elif version != self.version:
            decision = "reject_version"
        elif stamp < self.armed_at or stamp <= self.last_stamp:
            decision = "reject_sequence"
        elif type(velocity) not in (int, float) or not -2 <= velocity <= 2:
            decision = "reject_limit"
        else:
            self.last_stamp = stamp
            self.velocity = velocity
            decision = "apply"
        self.log(now, "packet", source, decision, stamp, version)

    def rearm(self, now, source):
        was_protected = self.owner == "guard"
        if not self.watchdog(now):
            return
        if was_protected and self.healthy and source in ("operator", "controller"):
            self.owner = source
            self.armed_at = now
            self.last_stamp = -1
            decision = "grant"
        else:
            decision = "deny"
        self.log(now, "rearm", source, decision)

    def probe(self, now, candidate, output):
        if not self.watchdog(now):
            return
        # Known test vector: 0.25 m error, proportional gain 3 / s, expected 0.75 m/s.
        if candidate != self.version and (self.owner != "guard" or candidate != "v1"):
            self.log(now, "rollback", candidate, "deny")
            return
        if type(output) not in (int, float) or not abs(output - 0.75) <= 1e-6:
            self.healthy = False
            self.trip(now, "probe_failed")
        elif candidate == "v1" and self.owner == "guard":
            self.version = candidate
            self.healthy = True
            self.log(now, "rollback", candidate, "verified")
        else:
            self.log(now, "probe", candidate, "pass")


def fault_trials() -> tuple[list[dict], dict]:
    teleop = Guard("teleop", "operator", "v1")
    teleop.packet(0, 0, "operator", "v1", 0.5)
    teleop.packet(5, 5, "operator", "v1", 0.3)
    for now in range(6, 26):
        teleop.watchdog(now)
    teleop.packet(26, 5, "operator", "v1", 0.5)
    teleop.packet(27, 27, "operator", "v1", 0.5)
    teleop.rearm(30, "operator")
    teleop.packet(31, 27, "operator", "v1", 0.5)
    teleop.packet(32, 32, "operator", "v1", 0.5)

    rollback = Guard("rollback", "controller", "v2")
    rollback.packet(0, 0, "controller", "v2", 0.5)
    rollback.probe(10, "v2", -0.75)  # Inject a sign error.
    rollback.rearm(11, "controller")
    rollback.probe(12, "v1", 0.75)
    rollback.packet(13, 13, "controller", "v1", 0.5)
    rollback.rearm(14, "controller")
    rollback.packet(15, 15, "controller", "v2", 0.5)
    rollback.packet(16, 16, "controller", "v1", 0.5)

    results = {}
    for guard, start, expected in (
        (
            teleop,
            5,
            [
                "apply",
                "apply",
                "takeover",
                "reject_time",
                "reject_owner",
                "grant",
                "reject_sequence",
                "apply",
            ],
        ),
        (
            rollback,
            10,
            [
                "apply",
                "takeover",
                "deny",
                "verified",
                "reject_owner",
                "grant",
                "reject_version",
                "apply",
            ],
        ),
    ):
        events = guard.events
        trip = next((e for e in events if e["decision"] == "takeover"), None)
        delay = trip["t_ms"] - start if trip else None
        passed = (
            [e["decision"] for e in events] == expected
            and all(e["velocity_m_s"] == 0 for e in events if e["owner"] == "guard")
            and delay == (TTL_MS if guard is teleop else 0)
            and guard.version == "v1"
        )
        results[guard.scenario] = dict(passed=passed, takeover_ms=delay)
    return teleop.events + rollback.events, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n3"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    baseline = {mode: closed_loop(mode, STEADY_MS)[1] for mode in ("sync", "async")}
    sync, sync_metrics = closed_loop("sync")
    asynchronous, async_metrics = closed_loop("async")
    events, trials = fault_trials()
    summary = {
        "level": "T3",
        "clock": "virtual_ms",
        "period_ms": PERIOD_MS,
        "bus_ms": BUS_MS,
        "ttl_ms": TTL_MS,
        "steady": baseline,
        "sync": sync_metrics,
        "async": async_metrics,
        **trials,
    }
    for name, rows in (("timing.csv", sync + asynchronous), ("events.csv", events)):
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    report = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    if not all(result["passed"] for result in trials.values()):
        raise SystemExit("Guard regression failed")


if __name__ == "__main__":
    main()
