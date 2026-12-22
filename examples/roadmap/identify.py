"""N6. Fit a viscously damped rotor and replay unseen torque sequences."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

DT = 0.01


@dataclass(frozen=True)
class Rotor:
    inertia: float  # kg m^2
    damping: float  # N m s / rad

    def __post_init__(self):
        if not (
            math.isfinite(self.inertia)
            and self.inertia > 0
            and math.isfinite(self.damping)
            and self.damping >= 0
        ):
            raise ValueError("non-physical rotor")
        # Without torque, each explicit Euler step multiplies speed by 1 - DT*b/J.
        if DT * self.damping / self.inertia >= 2:
            raise ValueError("reduce the Euler step for this damping and inertia")

    def advance(self, speed, torque):
        return speed + DT * (torque - self.damping * speed) / self.inertia


NOMINAL = Rotor(0.03, 0.12)
PLANT = Rotor(0.02, 0.08)


@dataclass(frozen=True)
class Sample:
    speed: float
    torque: float
    next_speed: float


def record(plant: Rotor, commands, initial_speed=0.0):
    """The applied torque includes a small, unmeasured periodic disturbance."""
    speed = initial_speed
    samples = []
    for k, torque in enumerate(commands):
        after = plant.advance(speed, torque + 0.002 * math.sin(0.67 * k))
        samples.append(Sample(speed, torque, after))
        speed = after
    return samples


def fit(samples: list[Sample]) -> Rotor:
    """Solve torque = inertia * acceleration + damping * speed by least squares."""
    aa = av = vv = at = vt = 0.0
    for row in samples:
        a = (row.next_speed - row.speed) / DT
        v = row.speed
        aa += a * a
        av += a * v
        vv += v * v
        at += a * row.torque
        vt += v * row.torque
    det = aa * vv - av * av
    if not math.isfinite(det) or det <= 1e-8 * aa * vv:
        raise ValueError("insufficient independent excitation")
    inertia = (at * vv - vt * av) / det
    damping = (vt * aa - at * av) / det
    return Rotor(inertia, damping)


def replay(samples: list[Sample], model: Rotor):
    if not samples:
        raise ValueError("replay needs an initial measurement")
    # Read the measured speed only at the very start. No teacher forcing.
    speed = samples[0].speed
    trace = []
    for row in samples:
        speed = model.advance(speed, row.torque)
        trace.append(speed)
    rmse = math.sqrt(mean((pred - row.next_speed) ** 2 for pred, row in zip(trace, samples)))
    return trace, rmse


def experiment():
    calibration = record(PLANT, [u for u in (0.32, -0.22, 0.12, -0.30) for _ in range(60)])
    fitted = fit(calibration)
    # Freeze the model before generating either held-out log. The last log
    # repeats the test command with a changed load to expose a model mismatch.
    commands = [0.25 * math.sin(0.055 * k) for k in range(300)]
    logs = {
        "fit": calibration,
        "holdout": record(PLANT, commands, 0.8),
        "load_change": record(Rotor(0.035, 0.10), commands, 0.8),
    }
    results = {
        "dt_s": DT,
        "nominal": asdict(NOMINAL),
        "fitted": asdict(fitted),
        "speed_rmse_rad_s": {},
    }
    rows = []
    for name, samples in logs.items():
        before, old = replay(samples, NOMINAL)
        after, new = replay(samples, fitted)
        results["speed_rmse_rad_s"][name] = {"nominal": old, "fitted": new}
        for k, row in enumerate(samples):
            rows.append(
                dict(
                    split=name,
                    t_s=round(k * DT, 4),
                    speed_rad_s=row.speed,
                    torque_nm=row.torque,
                    next_speed_rad_s=row.next_speed,
                    nominal_next_rad_s=before[k],
                    fitted_next_rad_s=after[k],
                )
            )
    return results, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n6"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    results, rows = experiment()
    with (out / "replay.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
