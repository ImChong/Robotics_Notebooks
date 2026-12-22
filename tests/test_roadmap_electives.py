"""Elective routes, calibration transfer, delayed feedback and held-out identification."""

import csv
import json
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from examples.roadmap import calibration, identify, slip


def test_exercise_links_have_a_unique_destination():
    roadmap = Path(__file__).resolve().parents[1] / "roadmap"
    pages = {p.name: p.read_text(encoding="utf-8") for p in roadmap.glob("*.md")}
    for name, body in pages.items():
        assert not re.search(r"\d+ tokens truncated", body), name
        for target, anchor in re.findall(r"\]\(([\w.-]*)#(lab-[a-z]\d+)\)", body):
            assert pages[target or name].count(f'id="{anchor}"') == 1, (name, target, anchor)


@pytest.mark.parametrize(
    "topic,host,consumers",
    [
        ("n4", "contact-manipulation", ["perceptive-locomotion"]),
        ("n5", "contact-manipulation", ["teleoperation", "imitation-learning"]),
        ("n6", "robot-modeling-digital-twin", ["car-racing", "sim2real"]),
    ],
)
def test_shared_exercises_link_back_to_the_owning_route(topic, host, consumers):
    roadmap = Path(__file__).resolve().parents[1] / "roadmap"
    filename = f"depth-{host}.md"
    source = (roadmap / filename).read_text(encoding="utf-8")
    link = f"({filename}#lab-{topic})"
    assert link in (roadmap / "README.md").read_text(encoding="utf-8")
    for consumer in consumers:
        target = f"depth-{consumer}.md"
        assert f"({target}#" in source
        assert link in (roadmap / target).read_text(encoding="utf-8")


def test_height_difference_cannot_detect_a_late_horizontal_pose():
    camera = calibration.calibrate(calibration.BOARD)
    assert camera == calibration.Camera(1.02, 120, -40, 1000)
    rows, fitted = calibration.evaluate(camera)
    delayed, late = calibration.evaluate(replace(camera, tx=camera.tx + 6))
    assert fitted["socket_xy_mm"] == pytest.approx(0.816)
    assert late["socket_xy_mm"] == pytest.approx(6.816)
    assert fitted["rise_error_mm"] == late["rise_error_mm"] == pytest.approx(-1.02)
    assert rows[-1]["xy_error"] < 3 < delayed[-1]["xy_error"]


def test_reject_unobservable_or_invalid_calibration():
    board = calibration.BOARD
    for invalid in (board[:2], (board[0], replace(board[2], raw=board[0].raw))):
        with pytest.raises(ValueError):
            calibration.calibrate(invalid)
    for change in (dict(raw=0), dict(u=float("inf")), dict(x=float("nan"))):
        with pytest.raises(ValueError):
            calibration.calibrate((replace(board[0], **change), *board[1:]))
    points = calibration.HELD_OUT
    for invalid in (points[:-1], (*points, points[0]), (*points[:-1], replace(points[-1], raw=-1))):
        with pytest.raises(ValueError):
            calibration.evaluate(calibration.calibrate(board), invalid)


def test_alarm_uses_only_arrived_increments():
    rows, result = slip.run("pull", "fusion")
    assert result["onset_tick"] == 5
    assert rows[5]["slip_mm"] == 0.8 and rows[5]["tactile_mm"] == 0
    assert rows[6]["normal_n"] == 2 and rows[7]["normal_n"] == 3
    assert result["alarm_tick"] == 7 and result["delay_ms"] == 40
    assert result["final_mm"] == 1.6
    assert rows[7]["visual_mm"] == 0 and rows[8]["visual_mm"] == pytest.approx(0.8)
    assert slip.run("occluded", "fusion")[1]["delay_ms"] == 40
    assert slip.run("touch_loss", "fusion")[1]["delay_ms"] == 60
    assert slip.run("touch_loss", "touch")[1]["missed"]
    assert slip.run("occluded", "vision")[1]["missed"]


def test_transients_and_false_alarms():
    assert not slip.run("steady", "touch")[1]["false_alarm"]
    assert slip.run("glare", "vision")[1]["false_alarm"]
    assert slip.run("glare", "fusion")[1]["peak_n"] == 2
    assert not slip.above_threshold(2 * (1.6 - 1.5))


@pytest.mark.parametrize(
    "mode,alarm,last,mm",
    [("fixed", None, 8, 4.8), ("vision", 8, 9, 4), ("touch", 7, 14, 4), ("fusion", 7, 14, 4)],
)
def test_alarm_cannot_arrest_overload(mode, alarm, last, mm):
    rows, result = slip.run("overload", mode)
    assert result["alarm_tick"] == alarm
    assert result["status"] == "stop"
    assert rows[-1]["tick"] == last and rows[-1]["slip_mm"] == mm
    assert all(row["slip_mm"] < 4 and row["normal_n"] <= 3 for row in rows[:-1])


def test_only_the_first_log_is_used_for_fitting():
    result, rows = identify.experiment()
    train = [
        identify.Sample(r["speed_rad_s"], r["torque_nm"], r["next_speed_rad_s"])
        for r in rows
        if r["split"] == "fit"
    ]
    assert len(train) == 240
    assert result["fitted"] == asdict(identify.fit(train))
    errors = result["speed_rmse_rad_s"]
    assert errors["holdout"]["fitted"] < errors["holdout"]["nominal"]
    assert errors["load_change"]["fitted"] > errors["load_change"]["nominal"]


def test_rollout_uses_initial_speed_only():
    samples = identify.record(identify.PLANT, [0.2] * 3, initial_speed=1)
    altered = [samples[0], identify.Sample(99, 0.2, -88), samples[2]]
    first, error = identify.replay(samples, identify.NOMINAL)
    second, changed = identify.replay(altered, identify.NOMINAL)
    assert first == second and changed > error
    with pytest.raises(ValueError):
        identify.replay([], identify.NOMINAL)


def test_fit_rejects_degenerate_data_and_unstable_euler_step():
    sample = identify.Sample
    with pytest.raises(ValueError, match="excitation"):
        identify.fit([sample(1, 0.1, 1), sample(2, 0.2, 2)])
    with pytest.raises(ValueError, match="Euler"):
        identify.fit([sample(0, 0.1, 1), sample(1, 0.2, 0)])
    assert identify.Rotor(0.01, 0).advance(2, 0) == 2


@pytest.mark.parametrize(
    "module,log", [(calibration, "points.csv"), (slip, "feedback.csv"), (identify, "replay.csv")]
)
def test_standalone_cli(tmp_path, module, log):
    script = Path(module.__file__).resolve()
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, "-I", "-S", str(script), "--out", str(out)], cwd=tmp_path, check=True
    )
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))
    with (out / log).open(encoding="utf-8") as file:
        assert next(csv.DictReader(file))
