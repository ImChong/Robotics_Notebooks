"""N5. Toy slip feedback at one fingertip. Other fingers hold the fixture."""

import argparse
import csv
import json
from pathlib import Path

PERIOD_MS = 20
MODES = ("fixed", "vision", "touch", "fusion")
SCENES = ("steady", "pull", "occluded", "touch_loss", "glare", "overload")


def above_threshold(value):
    # Match the precision of cumulative displacement at the 0.2 mm boundary.
    return value is not None and round(value, 9) > 0.2


def run(scene: str, mode: str):
    """A decision at tick k sees past measurements only, then moves the object."""
    if scene not in SCENES or mode not in MODES:
        raise ValueError("unknown scene or mode")
    normal = 2.0
    displacement = 0.0
    onset = alarm = None
    increments = []
    rows = []
    for k in range(20):
        load = 0.7
        if k >= 5 and scene not in ("steady", "glare"):
            load = 1.6 if scene == "overload" else 1.4

        # Camera delivers a displacement increment three periods later.
        visual = increments[k - 3] if k >= 3 and scene != "occluded" else None
        if scene == "glare" and k == 8:
            visual = 0.8
        tactile = increments[k - 1] if k and scene != "touch_loss" else None

        # A transient at a single tactile sample must not cause a correction.
        if k == 2 and scene != "touch_loss":
            tactile = 0.5
        camera_alert = above_threshold(visual)
        pad_alert = above_threshold(tactile) and above_threshold(rows[-1]["tactile_mm"])
        # A valid quiet pad vetoes a spurious camera alarm. Missing is not quiet.
        raised = {
            "fixed": False,
            "vision": camera_alert,
            "touch": pad_alert,
            "fusion": pad_alert or (tactile is None and camera_alert),
        }[mode]
        if raised and alarm is None:
            alarm = k
            normal = 3.0  # one bounded correction, never ratchet the force up

        # A quasistatic proxy with 2 mm displacement per N of excess load per tick.
        dx = 2 * max(0.0, load - 0.5 * normal)
        if dx > 0 and onset is None:
            onset = k
        displacement = round(displacement + dx, 9)
        increments.append(dx)
        rows.append(
            dict(
                scene=scene,
                mode=mode,
                tick=k,
                load_n=load,
                visual_mm=visual,
                tactile_mm=tactile,
                normal_n=normal,
                slip_mm=displacement,
            )
        )
        if displacement >= 4:
            break
    outcome = dict(
        scene=scene,
        mode=mode,
        onset_tick=onset,
        alarm_tick=alarm,
        delay_ms=(alarm - onset) * PERIOD_MS if alarm is not None and onset is not None else None,
        missed=onset is not None and alarm is None,
        false_alarm=alarm is not None and (onset is None or alarm < onset),
        final_mm=round(displacement, 6),
        peak_n=normal,
        status="stop" if displacement >= 4 else "held",
    )
    return rows, outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap/n5"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with (out / "feedback.csv").open("w", encoding="utf-8", newline="") as file:
        writer = None
        for scene in SCENES:
            for mode in MODES:
                rows, outcome = run(scene, mode)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=rows[0])
                    writer.writeheader()
                writer.writerows(rows)
                results.append(outcome)
                print(scene, mode, outcome["status"], outcome["final_mm"], "mm")
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
