"""复跑 L4.1 的平面教学模型。时间用 s，位置用 mm，速度用 mm/s。"""

import math
import sys
from pathlib import Path

# 从任意工作目录直接运行，也使用仓库中的同一份控制器和验收判据。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    from examples.roadmap import run, walk
finally:
    sys.path.pop(0)


def _frame(row: dict) -> dict:
    feet = {"L": row["left_x_m"], "R": row["right_x_m"]}
    contacts = [feet[side] for side in row["support"]]
    # Englsberger & Ott (2012) 式 (2) 的恒高倒立摆。用仿真真值做事后诊断，不回送控制器。
    xi = row["x_m"] + row["vx_m_s"] / math.sqrt(walk.W2)
    return dict(
        t=row["t_s"],
        sensor=row["sensor_s"],
        lo=1000 * (min(contacts) - walk.HALF_FOOT),
        hi=1000 * (max(contacts) + walk.HALF_FOOT),
        zmp=None if row["zmp_m"] is None else 1000 * row["zmp_m"],
        cmd=None if row["cmd_zmp_m"] is None else 1000 * row["cmd_zmp_m"],
        xi=1000 * xi,
        x=1000 * row["x_m"],
        v=1000 * row["vx_m_s"],
        ref=1000 * row["ref_x_m"],
        support=row["support"],
    )


def _check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} 复跑得到 {actual!r}，预期 {expected!r}")


def _summary(frames: list[dict]) -> dict:
    errors = [f["x"] - f["ref"] for f in frames]
    # 251 次测量，只有前 250 次对应控制区间。
    clipped = [f["t"] for f in frames[:-1] if f["cmd"] != f["zmp"]]
    return dict(
        rmse=math.sqrt(sum(e * e for e in errors) / len(errors)),
        final=abs(errors[-1]),
        ratio=len(clipped) / (len(frames) - 1),
        first_clip=clipped[0] if clipped else None,
    )


def load() -> dict[str, list[dict]]:
    """按 0–250 拍返回两组未取整的记录。片中引用的数字变化时停止构建。"""
    _check("模型参数", (walk.DT, walk.STEPS, walk.W2, walk.DELAY), (0.02, 250, 9.81 / 0.80, 8))
    result = {}
    pushes = {}
    for name, rmse, ratio, first_clip in (
        ("delayed", 31.04, 0.16, 1.62),
        ("repaired", 0.82, 0.0, None),
    ):
        rows, report = run.evaluate(walk.FEEDBACK, 10, name)
        _check(f"{name} 全程", (len(rows), report["status"]), (251, "finished"))
        _check(f"{name} 验收", report["passed"], name == "repaired")
        pushes[name] = [r["push_m_s"] for r in rows]
        frames = [_frame(r) for r in rows]
        result[name] = frames
        for k, f in enumerate(frames):
            stale = name == "delayed" and 50 <= k < 125
            sensor = (k - walk.DELAY if stale else k) * walk.DT
            _check(f"{name} 第 {k} 拍时刻", (f["t"], f["sensor"]), (k * walk.DT, sensor))
            if k < walk.STEPS:
                _check(f"{name} 第 {k} 拍投影", f["zmp"], min(f["hi"], max(f["lo"], f["cmd"])))
        _check(f"{name} 终止帧", (frames[-1]["cmd"], frames[-1]["zmp"]), (None, None))
        stats = _summary(frames)
        _check(f"{name} 质心 RMSE (mm)", round(stats["rmse"], 2), rmse)
        _check(f"{name} 限幅率", stats["ratio"], ratio)
        _check(f"{name} 首次限幅 (s)", stats["first_clip"], first_clip)
        _check(
            f"{name} 单支撑",
            (frames[65]["support"], frames[65]["lo"], frames[65]["hi"]),
            ("L", -80, 80),
        )
        _check(
            f"{name} 落地",
            (frames[69]["support"], frames[70]["support"], frames[70]["hi"]),
            ("L", "LR", 200),
        )

    old, fixed = result["delayed"], result["repaired"]
    _check("故障前记录", old[:50], fixed[:50])
    _check("全程速度扰动", pushes["delayed"], pushes["repaired"])
    _check("1.00 s 采样时刻", (old[50]["sensor"], fixed[50]["sensor"]), (0.84, 1.00))
    for name, row, expected in (
        ("1.30 s 旧观测", old[65], (-7.86, 118.61)),
        ("1.30 s 已修复", fixed[65], (15.07, 56.79)),
    ):
        _check(f"{name} (ZMP, ξ) mm", (round(row["zmp"], 2), round(row["xi"], 2)), expected)
    _check("1.40 s 旧组 ξ (mm)", round(old[70]["xi"], 2), 161.07)
    _check(
        "1.60 s 自测 (mm)", (round(old[80]["zmp"], 2), round(old[80]["xi"], 2)), (197.91, 205.82)
    )
    _check("1.62 s 请求与执行 (mm)", (round(old[81]["cmd"], 2), old[81]["zmp"]), (210.11, 200))
    _check("5.00 s 旧组终点误差 (mm)", round(abs(old[-1]["x"] - old[-1]["ref"]), 2), 0.10)
    return result


if __name__ == "__main__":
    print("平面教学仿真 · feedback · seed=10 · 位置单位 mm")
    for condition, frames in load().items():
        print(condition)
        for k in (50, 65, 70, 80, 81):
            f = frames[k]
            print(
                f"  {f['t']:.2f} s  采样 {f['sensor']:.2f} s  {f['support']} "
                f"[{f['lo']:.0f}, {f['hi']:.0f}]  请求 {f['cmd']:.2f}  "
                f"执行 {f['zmp']:.2f}  ξ {f['xi']:.2f}"
            )
        stats = _summary(frames)
        print(
            f"  全程 RMSE {stats['rmse']:.2f}  终点误差 {stats['final']:.2f}  "
            f"限幅率 {stats['ratio']:.0%}"
        )
