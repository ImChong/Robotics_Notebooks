"""N1. Delayed proprioception in the shared planar walking task. SI units."""

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from . import walk
else:
    import walk

DT = walk.DT
G = 9.81
ENCODER_SD = 0.006
LOAD_THRESHOLD = 0.5
CONDITIONS = ("nominal", "slip", "dropout")
ESTIMATORS = ("imu", "fixed", "weighted")
SLIP = range(86, 106)
DROPOUT = range(80, 120)


@dataclass(frozen=True)
class Sample:
    clock_s: float
    gyro_rad_s: float
    fx_m_s2: float
    fz_m_s2: float
    foot_relative_m_s: float | None
    load_fraction: float | None


@dataclass(frozen=True)
class Calibration:
    clock_offset_s: float
    gyro_bias_rad_s: float
    fx_bias_m_s2: float
    fz_bias_m_s2: float


def pitch(t: float) -> float:
    # Prescribed IMU orientation, independent of the constant-height point mass.
    return 0.035 * math.sin(math.pi * max(0.0, t))


def measure(rng, k, v, acceleration, condition):
    """A stance foot encoder proxy. Slip corrupts its constraint, not the support polygon."""
    t = k * DT
    angle = pitch(t)
    rate = (angle - pitch(t - DT)) / DT
    c, s = math.cos(angle), math.sin(angle)
    # Draw the same noise even when a packet will be lost.
    relative = -v + rng.gauss(0, ENCODER_SD)
    if condition == "slip" and k in SLIP:
        relative += 0.24
    # Near support transfers the measured foot carries only part of the load.
    load = 0.35 if k in (40, 70, 82, 108, 120, 150) else 1.0
    missing = condition == "dropout" and k in DROPOUT
    drift = 0.018 if k >= 0 else 0.0
    return Sample(
        t + 0.007,
        rate + 0.008 + rng.gauss(0, 0.002),
        acceleration * c + G * s + 0.045 + drift + rng.gauss(0, 0.04),
        -acceleration * s + G * c - 0.030 + rng.gauss(0, 0.04),
        None if missing else relative,
        None if missing else load,
    )


def calibrate(seed: int) -> Calibration:
    """Independent level, stationary samples with synchronized reference pulses."""
    rng = random.Random(1000 + seed)
    frames = [measure(rng, k, 0, 0, "nominal") for k in range(-101, -1)]
    return Calibration(
        statistics.mean(f.clock_s - k * DT for k, f in enumerate(frames, -101)),
        statistics.mean(f.gyro_rad_s for f in frames),
        statistics.mean(f.fx_m_s2 for f in frames),
        statistics.mean(f.fz_m_s2 for f in frames) - G,
    )


@dataclass
class Estimate:
    x: float = 0.0
    v: float = 0.0
    theta: float = 0.0
    variance: float = ENCODER_SD**2
    last_contact_s: float | None = None

    def update(self, sample: Sample, cal: Calibration, method: str, t: float) -> dict:
        """One delivered sample. No plant state, fault label or future measurement."""
        if method not in ESTIMATORS:
            raise ValueError(method)
        sensor = sample.clock_s - cal.clock_offset_s
        if sensor > t + 1e-10:
            raise ValueError("sample from the future")
        self.theta += DT * (sample.gyro_rad_s - cal.gyro_bias_rad_s)
        ax = (sample.fx_m_s2 - cal.fx_bias_m_s2) * math.cos(self.theta) - (
            sample.fz_m_s2 - cal.fz_bias_m_s2
        ) * math.sin(self.theta)
        prior = self.v + ax * DT
        self.variance += (0.05 * DT) ** 2
        confidence, gain, innovation = 0.0, 0.0, None
        updated = prior
        if (
            method != "imu"
            and sample.load_fraction is not None
            and sample.load_fraction >= LOAD_THRESHOLD
            and sample.foot_relative_m_s is not None
        ):
            self.last_contact_s = sensor
            innovation = -sample.foot_relative_m_s - prior
            r = ENCODER_SD**2
            scale = 3 * math.sqrt(self.variance + r)
            confidence = 1.0 if method == "fixed" else 1 / (1 + (innovation / scale) ** 4)
            gain = self.variance / (self.variance + r / confidence)
            updated += gain * innovation
            self.variance *= 1 - gain
        self.x += (self.v + updated) * DT / 2
        self.v = updated
        return dict(
            sensor_s=sensor,
            delay_s=t - sensor,
            contact_age_s=None if self.last_contact_s is None else t - self.last_contact_s,
            innovation_m_s=innovation,
            gain=gain,
            confidence=confidence,
            est_pitch_rad=self.theta,
            est_x_m=self.x,
            est_vx_m_s=self.v,
        )


def simulate(policy: walk.Policy, seed: int, condition: str, estimator: str) -> list[dict]:
    if condition not in CONDITIONS or estimator not in ESTIMATORS:
        raise ValueError((condition, estimator))
    rng = random.Random(seed)
    push = rng.choice((-1, 1)) * rng.uniform(0.04, 0.08)
    cal, state = calibrate(seed), Estimate()
    # The initial packet was taken during the last stationary interval.
    sample = measure(rng, -1, 0, 0, condition)
    x = v = last_v = 0.0
    omega = math.sqrt(walk.W2)
    c, s = math.cosh(omega * DT), math.sinh(omega * DT)
    rows = []
    for k in range(walk.STEPS + 1):
        t = k * DT
        ref, speed, z_ref = walk.reference(t)
        contacts = {side: px for side, (px, h) in walk.feet(k).items() if h == 0}
        lo, hi = min(contacts.values()) - walk.HALF_FOOT, max(contacts.values()) + walk.HALF_FOOT
        impulse = push if k == 94 else 0.0
        v += impulse
        estimate = state.update(sample, cal, estimator, t)
        # Only the delivered estimate and the known reference enter either policy.
        cmd = z_ref + policy.correction(state.x - ref, state.v - speed)
        zmp = min(hi, max(lo, cmd))
        status = "running" if k < walk.STEPS else "finished"
        if x < lo - 0.08 or x > hi + 0.08:
            status = "fall_proxy"
        rows.append(
            dict(
                controller=policy.name,
                seed=seed,
                condition=condition,
                estimator=estimator,
                t_s=t,
                **asdict(sample),
                **estimate,
                support="".join(contacts),
                ref_x_m=ref,
                ref_vx_m_s=speed,
                x_m=x,
                vx_m_s=v,
                push_m_s=impulse,
                sensor_vx_m_s=last_v,
                sensor_pitch_rad=pitch(t - DT),
                cmd_zmp_m=cmd if status == "running" else None,
                zmp_m=zmp if status == "running" else None,
                status=status,
            )
        )
        if status != "running":
            break
        # A new measurement is available to the controller only on the NEXT tick.
        sample = measure(rng, k, v, (v - last_v) / DT, condition)
        last_v = v
        x, v = zmp + (x - zmp) * c + v * s / omega, (x - zmp) * omega * s + v * c
    return rows


def metrics(rows: list[dict]) -> dict:
    def rms(left, right):
        return math.sqrt(statistics.mean((r[left] - r[right]) ** 2 for r in rows))

    end = rows[-1]
    return dict(
        controller=end["controller"],
        seed=end["seed"],
        condition=end["condition"],
        estimator=end["estimator"],
        status=end["status"],
        duration_s=end["t_s"],
        pitch_rmse_rad=rms("est_pitch_rad", "sensor_pitch_rad"),
        sensor_rmse_m_s=rms("est_vx_m_s", "sensor_vx_m_s"),
        estimation_rmse_m_s=rms("est_vx_m_s", "vx_m_s"),
        velocity_drift_m_s=end["est_vx_m_s"] - end["sensor_vx_m_s"],
        velocity_rmse_m_s=rms("vx_m_s", "ref_vx_m_s"),
        max_delay_s=max(r["delay_s"] for r in rows),
        max_contact_age_s=max(
            (r["contact_age_s"] for r in rows if r["contact_age_s"] is not None), default=None
        ),
        saturation_ratio=sum(r["cmd_zmp_m"] != r["zmp_m"] for r in rows[:-1]) / (len(rows) - 1),
    )


def replay(seed: int, condition: str) -> dict:
    """One independent prescribed trajectory, one packet stream for all filters."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    rng, cal = random.Random(2000 + seed), calibrate(seed)
    states = {name: Estimate() for name in ESTIMATORS}
    squared = dict.fromkeys(ESTIMATORS, 0.0)
    last_v = 0.0
    for k in range(walk.STEPS):
        _, v, _ = walk.reference(k * DT)
        packet = measure(rng, k, v, (v - last_v) / DT, condition)
        for name, state in states.items():
            state.update(packet, cal, name, (k + 1) * DT)
            squared[name] += (state.v - v) ** 2
        last_v = v
    return dict(
        seed=seed,
        condition=condition,
        **{f"{name}_rmse_m_s": math.sqrt(total / walk.STEPS) for name, total in squared.items()},
    )


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    policies = (walk.FEEDBACK, walk.fit_ppo(walk.fit_bc()))
    reports = []
    with (out / "steps.csv").open("w", newline="", encoding="utf-8") as file:
        for policy in policies:
            for condition in CONDITIONS:
                for seed in walk.TEST:
                    for estimator in ESTIMATORS:
                        rows = simulate(policy, seed, condition, estimator)
                        if not reports:
                            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                            writer.writeheader()
                        writer.writerows(rows)
                        reports.append(metrics(rows))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    offline = [replay(seed, condition) for condition in CONDITIONS for seed in walk.TEST]
    with (out / "replay.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(offline[0]))
        writer.writeheader()
        writer.writerows(offline)
    summary = dict(
        model=walk.VERSION,
        dt_s=DT,
        load_threshold=LOAD_THRESHOLD,
        calibration={str(seed): asdict(calibrate(seed)) for seed in walk.TEST},
        policies=[asdict(policy) for policy in policies],
        episodes=len(reports),
        fall_proxy_count=sum(r["status"] == "fall_proxy" for r in reports),
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n1"))
    result = run(parser.parse_args().out)
    print(f"{result['episodes']} episodes, {result['fall_proxy_count']} fall proxies")
