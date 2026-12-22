"""N4. One downward RGB-D camera, two held-out tasks. Distances are in mm."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Mark:
    name: str
    u: float
    v: float
    raw: float  # depth along the optical axis, before scale correction
    x: float
    y: float
    z: float


# Independent reference positions in the base frame. Only the two board
# heights below may be used to calibrate depth scale and translation.
BOARD = (
    Mark("near-a", 220, 240, 500, 18, -40, 490),
    Mark("near-b", 320, 340, 500, 120, -142, 490),
    Mark("far-a", 370, 240, 1000, 222, -40, -20),
    Mark("far-b", 320, 190, 1000, 120, 62, -20),
)
HELD_OUT = (
    Mark("socket", 345.5, 265, 800, 160.8, -80.8, 184),
    Mark("floor", 280, 260, 980, 40.032, -79.984, 0.4),
    Mark("step", 360, 220.5, 881, 191.808, -4.096, 102.4),
)


@dataclass(frozen=True)
class Camera:
    scale: float
    tx: float
    ty: float
    tz: float

    def project(self, point: Mark):
        d = self.scale * point.raw
        if not math.isfinite(d) or d <= 0 or point.raw <= 0:
            raise ValueError("missing or invalid optical depth")
        # Known orientation diag(1, -1, -1). Principal point (320, 240).
        xyz = self.tx + (point.u - 320) * d / 500, self.ty - (point.v - 240) * d / 500, self.tz - d
        if not all(map(math.isfinite, xyz)):
            raise ValueError("non-finite projection")
        return xyz


def check_references(points):
    if len({p.name for p in points}) != len(points):
        raise ValueError("duplicate reference name")
    if any(not all(map(math.isfinite, (p.x, p.y, p.z))) for p in points):
        raise ValueError("non-finite reference position")


def calibrate(board: tuple[Mark, ...]) -> Camera:
    check_references(board)
    if len({p.z for p in board}) < 2 or any(not math.isfinite(p.raw) or p.raw <= 0 for p in board):
        raise ValueError("need valid depths from at least two board heights")
    d0, z0 = mean(p.raw for p in board), mean(p.z for p in board)
    spread = sum((p.raw - d0) ** 2 for p in board)
    if not spread:
        raise ValueError("depth scale and camera height are confounded")
    scale = -sum((p.raw - d0) * (p.z - z0) for p in board) / spread
    local = Camera(scale, 0, 0, 0)
    points = [local.project(p) for p in board]
    tx = mean(p.x - q[0] for p, q in zip(board, points))
    ty = mean(p.y - q[1] for p, q in zip(board, points))
    return Camera(scale, tx, ty, z0 + scale * d0)


def evaluate(camera: Camera, points=HELD_OUT):
    check_references(points)
    if not {"socket", "floor", "step"} <= {p.name for p in points}:
        raise ValueError("need socket, floor and step for held-out evaluation")
    estimates = {p.name: camera.project(p) for p in points}
    rows = []
    for p in points:
        x, y, z = estimates[p.name]
        rows.append(
            dict(
                **asdict(p),
                x_est=x,
                y_est=y,
                z_est=z,
                xy_error=math.hypot(x - p.x, y - p.y),
                z_error=z - p.z,
            )
        )
    heights = {p.name: p.z for p in points}
    step = estimates["step"][2] - estimates["floor"][2]
    metrics = dict(
        socket_xy_mm=next(row["xy_error"] for row in rows if row["name"] == "socket"),
        max_abs_z_mm=max(abs(row["z_error"]) for row in rows),
        rise_mm=step,
        rise_error_mm=step - (heights["step"] - heights["floor"]),
    )
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n4"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fitted = calibrate(BOARD)
    cases = {
        "nominal": Camera(1, 125, -40, 1000),
        "calibrated": fitted,
        "late_pose": Camera(fitted.scale, fitted.tx + 6, fitted.ty, fitted.tz),
    }
    results = {}
    with (out / "points.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case",
                *Mark.__annotations__,
                "x_est",
                "y_est",
                "z_est",
                "xy_error",
                "z_error",
            ],
        )
        writer.writeheader()
        for name, camera in cases.items():
            rows, metrics = evaluate(camera)
            results[name] = {"camera": asdict(camera), **metrics}
            writer.writerows(dict(case=name, **r) for r in rows)
            print(
                name,
                "socket xy / signed rise error (mm)",
                round(metrics["socket_xy_mm"], 3),
                round(metrics["rise_error_mm"], 3),
            )
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
