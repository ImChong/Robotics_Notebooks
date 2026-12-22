"""N1. Sensor timing, rejected contacts, paired replay and closed-loop consumers."""

import csv
import json
import math
import subprocess
import sys
from dataclasses import replace
from itertools import product

import pytest

from examples.roadmap import estimation as lab
from examples.roadmap import walk


def test_calibration_gravity_and_causality():
    cal = lab.calibrate(10)
    assert cal.clock_offset_s == pytest.approx(0.007)
    assert cal.gyro_bias_rad_s == pytest.approx(0.008, abs=0.001)
    assert cal.fx_bias_m_s2 == pytest.approx(0.045, abs=0.015)
    assert cal.fz_bias_m_s2 == pytest.approx(-0.030, abs=0.015)
    # A tilted stationary sensor sees gravity on both axes, but no horizontal acceleration.
    angle = 0.2
    sample = lab.Sample(
        cal.clock_offset_s,
        cal.gyro_bias_rad_s,
        lab.G * math.sin(angle) + cal.fx_bias_m_s2,
        lab.G * math.cos(angle) + cal.fz_bias_m_s2,
        None,
        None,
    )
    state = lab.Estimate(theta=angle)
    result = state.update(sample, cal, "imu", lab.DT)
    assert result["est_vx_m_s"] == pytest.approx(0)
    assert result["delay_s"] == pytest.approx(lab.DT)
    with pytest.raises(ValueError, match="future"):
        state.update(replace(sample, clock_s=1), cal, "imu", lab.DT)


def test_filter_uses_load_threshold_and_innovation_separately():
    cal = lab.Calibration(0, 0, 0, 0)
    frame = lab.Sample(0, 0, 0, lab.G, 0.24, lab.LOAD_THRESHOLD)
    fixed = lab.Estimate().update(frame, cal, "fixed", lab.DT)
    weighted = lab.Estimate().update(frame, cal, "weighted", lab.DT)
    assert fixed["innovation_m_s"] == pytest.approx(-0.24)
    assert 0 < weighted["confidence"] < 0.001 < fixed["confidence"]
    assert 0 < weighted["gain"] < fixed["gain"] < 1
    for method in ("fixed", "weighted"):
        for invalid in (replace(frame, load_fraction=0.1), replace(frame, foot_relative_m_s=None)):
            state = lab.Estimate()
            previous = state.variance
            record = state.update(invalid, cal, method, lab.DT)
            assert record["gain"] == 0 and record["confidence"] == 0
            assert state.variance > previous


def test_delay_drop_and_recovery_have_distinct_clocks():
    nominal = lab.simulate(walk.FEEDBACK, 10, "nominal", "weighted")
    rows = lab.simulate(walk.FEEDBACK, 10, "dropout", "weighted")
    first = lab.DROPOUT.start + 1
    stop = lab.DROPOUT.stop + 1
    for k in range(first):
        assert rows[k]["cmd_zmp_m"] == nominal[k]["cmd_zmp_m"]
    for row in rows[first:stop]:
        assert row["foot_relative_m_s"] is None
        assert row["confidence"] == 0
        assert row["delay_s"] == pytest.approx(lab.DT)
    assert rows[stop]["contact_age_s"] > lab.DT  # first restored packet is lightly loaded
    assert rows[stop + 1]["contact_age_s"] == pytest.approx(lab.DT)
    assert lab.metrics(rows)["max_contact_age_s"] == pytest.approx(0.84)


def test_push_changes_plant_before_the_delayed_observation():
    rows = lab.simulate(walk.FEEDBACK, 10, "nominal", "weighted")
    before, pushed, delivered = rows[93:96]
    omega = math.sqrt(walk.W2)
    v = before["vx_m_s"] * math.cosh(omega * lab.DT)
    v += (before["x_m"] - before["zmp_m"]) * omega * math.sinh(omega * lab.DT)
    assert pushed["vx_m_s"] - v == pytest.approx(pushed["push_m_s"])
    assert pushed["sensor_vx_m_s"] == before["vx_m_s"]
    assert delivered["sensor_vx_m_s"] == pushed["vx_m_s"]
    assert delivered["t_s"] == pytest.approx(1.90)


def test_fixed_trajectory_replay_has_no_feedback_or_noise_confound():
    for seed in walk.TEST:
        nominal = lab.replay(seed, "nominal")
        slip = lab.replay(seed, "slip")
        assert slip["imu_rmse_m_s"] == nominal["imu_rmse_m_s"]
        assert nominal["fixed_rmse_m_s"] < 0.01
        assert slip["weighted_rmse_m_s"] < slip["fixed_rmse_m_s"]


def test_both_policies_act_on_estimates_and_record_terminal_failure():
    for policy in (walk.FEEDBACK, walk.fit_ppo(walk.fit_bc())):
        rows = lab.simulate(policy, 10, "slip", "fixed")
        assert rows[-1]["status"] == "fall_proxy" and len(rows) < walk.STEPS + 1
        assert rows[-1]["cmd_zmp_m"] is None
        assert lab.metrics(rows)["saturation_ratio"] > 0
        for row in rows[:-1]:
            ref, speed, z_ref = walk.reference(row["t_s"])
            expected = z_ref + policy.correction(row["est_x_m"] - ref, row["est_vx_m_s"] - speed)
            assert row["cmd_zmp_m"] == pytest.approx(expected)
        weighted = lab.simulate(policy, 10, "slip", "weighted")
        assert weighted[-1]["status"] == "finished"
        assert lab.metrics(weighted)["velocity_rmse_m_s"] < 0.03
        assert weighted == lab.simulate(policy, 10, "slip", "weighted")


def test_cli_outputs_keep_all_pairs(tmp_path):
    subprocess.run([sys.executable, lab.__file__, "--out", str(tmp_path)], check=True)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    with (tmp_path / "metrics.csv").open(encoding="utf-8") as file:
        reports = list(csv.DictReader(file))
    expected = set(product(("feedback", "ppo"), walk.TEST, lab.CONDITIONS, lab.ESTIMATORS))
    assert len(reports) == summary["episodes"] == len(expected) == 90
    assert {
        (r["controller"], int(r["seed"]), r["condition"], r["estimator"]) for r in reports
    } == expected
    assert summary["fall_proxy_count"] == sum(r["status"] == "fall_proxy" for r in reports) == 40
    for report in reports:
        failed = report["estimator"] == "imu" or (
            report["estimator"] == "fixed" and report["condition"] == "slip"
        )
        assert report["status"] == ("fall_proxy" if failed else "finished")
    with (tmp_path / "replay.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 15
    pushes = {}
    terminal = 0
    with (tmp_path / "steps.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            terminal += row["status"] != "running"
            push = float(row["push_m_s"])
            if push:
                assert float(row["t_s"]) == pytest.approx(1.88)
                assert 0.04 <= abs(push) <= 0.08
                key = (row["controller"], int(row["seed"]), row["condition"], row["estimator"])
                assert key not in pushes
                pushes[key] = push
    assert terminal == 90 and set(pushes) == expected
    for seed in walk.TEST:
        assert len({dv for key, dv in pushes.items() if key[1] == seed}) == 1
