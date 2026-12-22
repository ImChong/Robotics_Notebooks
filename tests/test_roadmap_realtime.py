"""Regression checks for the N3 timing and takeover exercise."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.roadmap import realtime as lab


def test_equal_work_and_causal_selection():
    assert len(lab.STEADY_MS) == len(lab.WORK_MS) == 100
    assert sum(lab.STEADY_MS) == sum(lab.WORK_MS) == 540
    for mode in ("sync", "async"):
        rows, result = lab.closed_loop(mode)
        _, baseline = lab.closed_loop(mode, lab.STEADY_MS)
        assert baseline["missed"] == baseline["stale"] == 0
        assert baseline["final_error_m"] < result["final_error_m"] < 1
        assert tuple(r["work_ms"] for r in rows) == lab.WORK_MS
        previous_ready = 0
        for r in rows:
            previous_ready = max(previous_ready, r["release_ms"]) + r["work_ms"]
            assert r["ready_ms"] == previous_ready
            selected = r["selected_tick"]
            if mode == "sync":
                assert selected == r["tick"]
                assert r["response_ms"] == r["age_ms"]
            else:
                completed = [s["tick"] for s in rows if s["ready_ms"] <= r["release_ms"]]
                assert selected == (completed[-1] if completed else None)
            if selected is not None:
                assert r["sensor_ms"] == rows[selected]["release_ms"]
                assert r["age_ms"] == r["send_ms"] - r["sensor_ms"]
            if selected is None or r["stale"]:
                assert not r["applied"] and r["velocity_m_s"] == 0
        assert result["miss_ratio"] == sum(r["missed"] for r in rows) / 100


def test_deadline_age_and_expiry_between_sends():
    # Exact deadline passes. At exact TTL the command is already invalid.
    rows, _ = lab.closed_loop("sync", (9, 19, 1))
    assert not rows[0]["missed"] and rows[0]["response_ms"] == lab.PERIOD_MS
    assert rows[1]["missed"] and rows[1]["stale"] and rows[1]["age_ms"] == lab.TTL_MS
    # A held 2 m/s command from t=10 expires at t=20, before the second send at t=30.
    assert rows[1]["x_m"] == 0.02
    _, result = lab.closed_loop("sync", (3,) * 99 + (11,))
    assert result["p99_response_ms"] == 4 < result["max_response_ms"] == 12
    rows, result = lab.closed_loop("async", (3,))
    assert rows[0]["age_ms"] is result["p99_age_ms"] is None
    with pytest.raises(ValueError):
        lab.closed_loop("sync", (3, float("nan")))


def test_ignored_packets_cannot_keep_actuator_alive_or_rearm_it():
    g = lab.Guard("teleop", "operator", "v1")
    g.packet(1, 0, "operator", "v1", 0.5)
    g.packet(2, 3, "operator", "v1", 0.5)
    g.packet(3, 0, "operator", "v1", 0.7)
    g.packet(4, 4, "controller", "v1", 0.7)
    g.packet(19, 19, "operator", "v1", 20)
    assert g.last_stamp == 0 and g.velocity == 0.5
    g.packet(20, 20, "operator", "v1", 0.5)
    assert g.velocity == 0 and g.owner == "guard"
    assert [e["decision"] for e in g.events] == [
        "apply",
        "reject_time",
        "reject_sequence",
        "reject_owner",
        "reject_limit",
        "takeover",
        "reject_owner",
    ]


def test_malformed_packets_do_not_refresh_watchdog():
    g = lab.Guard("teleop", "operator", "v1")
    g.packet(0, 0, "operator", "v1", 0.5)
    for stamp in (float("nan"), float("inf"), 1.5, True, -1, None):
        g.packet(5, stamp, "operator", "v1", 0.8)
        assert g.events[-1]["decision"] == "reject_time"
    g.packet(19, 19, "operator", "v1", None)
    assert g.events[-1]["decision"] == "reject_limit"
    assert g.last_stamp == 0 and g.velocity == 0.5
    g.watchdog(20)
    assert g.owner == "guard" and g.velocity == 0


def test_timeout_precedes_probe_and_requires_a_separate_rearm():
    g = lab.Guard("rollback", "controller", "v2")
    g.packet(0, 0, "controller", "v2", 0.5)
    g.probe(25, "v2", 0.75)
    assert g.events[-2]["event"] == "timeout"
    assert g.owner == "guard" and g.velocity == 0
    g.rearm(26, "controller")
    assert g.owner == "controller"
    g.rearm(46, "controller")  # This request first discovers a new timeout.
    assert g.events[-1]["decision"] == "deny" and g.owner == "guard"


def test_bad_local_clock_fails_closed_at_last_known_time():
    g = lab.Guard("teleop", "operator", "v1")
    g.packet(5, 5, "operator", "v1", 0.5)
    g.packet(4, 4, "operator", "v1", 0.7)
    g.rearm(float("nan"), "operator")
    g.probe(None, "v1", 0.75)
    assert g.owner == "guard" and g.velocity == 0
    assert len(g.events) == 4
    assert all(e["event"] == "invalid_clock" and e["t_ms"] == 5 for e in g.events[1:])


def test_rollback_requires_protection_and_a_valid_probe():
    g = lab.Guard("rollback", "controller", "v2")
    g.probe(1, "v1", 0.75)
    assert g.version == "v2" and g.events[-1]["decision"] == "deny"
    g.probe(2, "v2", -0.75)
    g.probe(3, "v1", float("nan"))
    g.rearm(4, "controller")
    assert g.version == "v2" and g.owner == "guard" and not g.healthy
    g.probe(5, "v1", 0.75)
    assert g.version == "v1" and g.owner == "guard" and g.healthy


def test_standalone_cli_and_downstream_evidence(tmp_path):
    script = Path(lab.__file__).resolve()
    out = tmp_path / "runs/roadmap/n3"
    subprocess.run([sys.executable, "-E", "-S", str(script)], cwd=tmp_path, check=True)
    report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert report["clock"] == "virtual_ms" and report["level"] == "T3"
    assert report["teleop"] == {"passed": True, "takeover_ms": 20}
    assert report["rollback"] == {"passed": True, "takeover_ms": 0}
    for mode, missed, stale in (("sync", 20, 5), ("async", 0, 20)):
        assert report[mode]["missed"] == missed and report[mode]["stale"] == stale
        assert report["steady"][mode]["work_ms"] == report[mode]["work_ms"]
    with (out / "timing.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200
    example = next(r for r in rows if r["mode"] == "async" and r["tick"] == "6")
    assert (example["response_ms"], example["age_ms"], example["applied"]) == ("1", "31", "False")
    with (out / "events.csv").open(encoding="utf-8", newline="") as f:
        events = {(e["scenario"], int(e["t_ms"])): e for e in csv.DictReader(f)}
    assert events["teleop", 25]["event"] == "timeout"
    assert events["teleop", 27]["decision"] == "reject_owner"
    assert events["teleop", 31]["decision"] == "reject_sequence"
    assert events["rollback", 12]["owner"] == "guard"
    assert events["rollback", 15]["decision"] == "reject_version"
    assert events["rollback", 16]["decision"] == "apply"
