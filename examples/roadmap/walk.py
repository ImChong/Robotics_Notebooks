"""Sagittal LIPM with prescribed feet. Lengths in metres, time in seconds."""

import math
import random
import statistics
from dataclasses import dataclass

DT = 0.02
STEPS = 250
W2 = 9.81 / 0.80
HALF_FOOT = 0.08
GOAL = 0.24
DELAY = 8
TRAIN = (0, 1, 2, 3)
PILOT = (4, 5, 6)
TEST = (10, 11, 12, 13, 14)
VERSION = "sagittal-lipm-v1"
SIGMA = 0.006  # metres, exploration in the *unprojected* action
PPO_BATCHES = 8


@dataclass(frozen=True)
class Policy:
    name: str
    position: float
    velocity: float

    def correction(self, dx: float, dv: float) -> float:
        return self.position * dx + self.velocity * dv


# ZMP feedback giving e'' + 8 e' + 16 e = 0 before sampling and clipping.
FEEDBACK = Policy("feedback", 1 + 16 / W2, 8 / W2)


def reference(t: float) -> tuple[float, float, float]:
    """Rest-to-rest quintic. Return x, v, and the nominal ZMP."""
    duration = 2.4
    u = min(1.0, max(0.0, (t - 0.7) / duration))
    x = GOAL * u**3 * (10 - 15 * u + 6 * u * u)
    v = GOAL * 30 * u * u * (1 - u) ** 2 / duration
    a = GOAL * 60 * u * (1 - u) * (1 - 2 * u) / duration**2
    return x, v, x - a / W2


def feet(k: int) -> dict[str, tuple[float, float]]:
    """Start/end ticks are in contact. The two feet are separated laterally."""
    pose = {"L": (0.0, 0.0), "R": (0.0, 0.0)}
    for side, start, stop, target in (
        ("R", 40, 70, 0.12),
        ("L", 82, 108, 0.24),
        ("R", 120, 150, 0.24),
    ):
        if k <= start:
            break
        u = min(1.0, (k - start) / (stop - start))
        origin = pose[side][0]
        pose[side] = (
            origin + (target - origin) * u**3 * (10 - 15 * u + 6 * u * u),
            0.04 * 16 * u * u * (1 - u) ** 2,
        )
    return pose


def simulate(
    policy: Policy, seed: int, condition: str, *, explore: random.Random | None = None
) -> list[dict]:
    """Observe, request ZMP, project to the support interval, then integrate."""
    if condition not in ("nominal", "delayed", "repaired"):
        raise ValueError(condition)
    rng = random.Random(seed)
    x, v = rng.uniform(-0.01, 0.01), rng.uniform(-0.02, 0.02)
    push = rng.choice((-1, 1)) * rng.uniform(0.04, 0.08)
    rows, samples = [], []
    previous = feet(0)
    omega = math.sqrt(W2)
    c, s = math.cosh(omega * DT), math.sinh(omega * DT)
    for k in range(STEPS + 1):
        t = k * DT
        ref, speed, z_ref = reference(t)
        pose = feet(k)
        contacts = {side: px for side, (px, pz) in pose.items() if pz == 0}
        lo, hi = min(contacts.values()) - HALF_FOOT, max(contacts.values()) + HALF_FOOT
        slip = max(
            abs(px - previous[side][0]) for side, px in contacts.items() if previous[side][1] == 0
        )
        previous = pose

        if k == 94:
            v += push
        samples.append((x + rng.gauss(0, 0.0008), v + rng.gauss(0, 0.003)))
        # M03: delayed reads the wrong buffer slot. Repaired selects the current sample.
        index = k - DELAY if condition == "delayed" and 50 <= k < 125 else k
        est_x, est_v = samples[index]
        cmd = z_ref + policy.correction(est_x - ref, est_v - speed)
        if explore is not None and k < STEPS:
            cmd += explore.gauss(0, SIGMA)
        zmp = min(hi, max(lo, cmd))
        rows.append(
            dict(
                seed=seed,
                controller=policy.name,
                condition=condition,
                t_s=t,
                sensor_s=index * DT,
                support="".join(contacts),
                left_x_m=pose["L"][0],
                left_z_m=pose["L"][1],
                right_x_m=pose["R"][0],
                right_z_m=pose["R"][1],
                ref_x_m=ref,
                ref_vx_m_s=speed,
                x_m=x,
                vx_m_s=v,
                est_x_m=est_x,
                est_vx_m_s=est_v,
                ref_zmp_m=z_ref,
                cmd_zmp_m=cmd,
                zmp_m=zmp,
                slip_m=slip,
                projection_m=abs(cmd - zmp),
                residual_m=max(lo - zmp, zmp - hi, 0.0),
                push_m_s=push if k == 94 else 0.0,
                status="running",
            )
        )
        if x < lo - 0.08 or x > hi + 0.08:
            rows[-1]["status"] = "fall_proxy"
            break
        if k == STEPS:
            rows[-1]["status"] = "finished"
            break
        # Exact zero-order hold solution of x'' = (g/h)(x - zmp).
        x, v = zmp + (x - zmp) * c + v * s / omega, (x - zmp) * omega * s + v * c
    # Terminal measurement has no following actuation interval.
    for key in ("cmd_zmp_m", "zmp_m", "projection_m", "residual_m"):
        rows[-1][key] = None
    return rows


def fit_bc() -> Policy:
    """Ridge regression of the expert's applied ZMP residual on training rollouts."""
    xx = vv = 1e-4
    xv = xy = vy = 0.0
    for seed in TRAIN:
        for r in simulate(FEEDBACK, seed, "nominal")[:-1]:
            x = r["est_x_m"] - r["ref_x_m"]
            v = r["est_vx_m_s"] - r["ref_vx_m_s"]
            y = r["zmp_m"] - r["ref_zmp_m"]
            xx += x * x
            vv += v * v
            xv += x * v
            xy += x * y
            vy += v * y
    det = xx * vv - xv * xv
    return Policy("bc", (vv * xy - xv * vy) / det, (xx * vy - xv * xy) / det)


def metrics(rows: list[dict]) -> dict:
    last = rows[-1]

    def rms(key1, key2):
        return math.sqrt(sum((r[key1] - r[key2]) ** 2 for r in rows) / len(rows))

    return dict(
        seed=last["seed"],
        controller=last["controller"],
        condition=last["condition"],
        duration_s=last["t_s"],
        status=last["status"],
        estimation_rmse_m=rms("est_x_m", "x_m"),
        com_rmse_m=rms("x_m", "ref_x_m"),
        velocity_rmse_m_s=rms("vx_m_s", "ref_vx_m_s"),
        saturation_ratio=sum(r["projection_m"] > 0 for r in rows[:-1]) / max(1, len(rows) - 1),
        max_slip_m=max(r["slip_m"] for r in rows),
        max_residual_m=max((r["residual_m"] for r in rows[:-1]), default=0.0),
        max_projection_m=max((r["projection_m"] for r in rows[:-1]), default=0.0),
        final_error_m=abs(last["x_m"] - GOAL),
        final_speed_m_s=abs(last["vx_m_s"]),
        recovery_s=next(
            (
                rows[k]["t_s"] - 1.88
                for k in range(94, len(rows) - 10)
                if all(
                    abs(r["vx_m_s"] - r["ref_vx_m_s"]) <= 0.02
                    and abs(r["x_m"] - r["ref_x_m"]) <= 0.01
                    for r in rows[k : k + 11]
                )
            ),
            None,
        ),
        first_stale_s=next((r["t_s"] for r in rows if r["sensor_s"] < r["t_s"]), None),
    )


def fit_ppo(bc: Policy) -> Policy:
    """PPO-Clip actor. Fixed variance, standardized Monte Carlo returns, no critic."""
    noise = random.Random(123)
    policy = Policy("ppo", bc.position, bc.velocity)
    for _ in range(PPO_BATCHES):
        batch = []
        for seed in TRAIN:
            rows = simulate(policy, seed, "nominal", explore=noise)
            value = -30.0 if rows[-1]["status"] == "fall_proxy" else 0.0
            for r, after in reversed(list(zip(rows, rows[1:]))):
                # State truth scores the outcome, never an actor input.
                error = (after["x_m"] - after["ref_x_m"]) / 0.01
                speed = (after["vx_m_s"] - after["ref_vx_m_s"]) / 0.05
                value = -(error**2 + speed**2 + (r["projection_m"] / 0.01) ** 2) + 0.98 * value
                x = r["est_x_m"] - r["ref_x_m"]
                v = r["est_vx_m_s"] - r["ref_vx_m_s"]
                action = r["cmd_zmp_m"] - r["ref_zmp_m"]
                batch.append((x, v, action, policy.correction(x, v), value))
        center = statistics.mean(r[-1] for r in batch)
        scale = statistics.pstdev(r[-1] for r in batch) + 1e-8
        # Keep the collection policy fixed for all epochs on this batch.
        for _ in range(4):
            gx = gv = 0.0
            for x, v, a, old, ret in batch:
                adv = (ret - center) / scale
                mu = policy.correction(x, v)
                ratio = math.exp(((a - old) ** 2 - (a - mu) ** 2) / (2 * SIGMA**2))
                if (adv > 0 and ratio > 1.2) or (adv < 0 and ratio < 0.8):
                    continue
                grad = ratio * adv * (a - mu) / SIGMA**2
                gx += grad * x
                gv += grad * v
            step = 0.04 / len(batch)
            policy = Policy("ppo", policy.position + step * gx, policy.velocity + step * gv)
    return policy
