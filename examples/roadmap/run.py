"""三个 CPU 项目和单条失败复跑。运行命令见同目录 README.md。"""

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

if __package__:
    from . import walk
    from .manipulation import COMMANDS, run_task
else:
    import walk
    from manipulation import COMMANDS, run_task

# Frozen after the pilot runs on seeds 4–6. These are NOT hardware limits.
LIMITS = dict(
    com_rmse_m=0.01,
    final_error_m=0.01,
    final_speed_m_s=0.02,
    saturation_ratio=0.05,
    max_slip_m=1e-9,
    max_residual_m=1e-9,
)
CONDITIONS = ("nominal", "delayed", "repaired")
MODEL = dict(
    version=walk.VERSION,
    dt_s=walk.DT,
    steps=walk.STEPS,
    half_foot_m=walk.HALF_FOOT,
    goal_m=walk.GOAL,
    g_over_h=walk.W2,
    delay_ticks=walk.DELAY,
    limits=LIMITS,
)


def evaluate(policy, seed, condition):
    rows = walk.simulate(policy, seed, condition)
    report = walk.metrics(rows)
    failures = [k for k, limit in LIMITS.items() if report[k] > limit]
    if report["status"] == "fall_proxy":
        failures.insert(0, "fall_proxy")
    report.update(passed=not failures, failures=failures, decision_s=rows[-1]["t_s"])
    return rows, report


def paired_interval(differences):
    """Five matched starts, not five independent policy training runs."""
    n = len(differences)
    if not 1 <= n <= 6:
        raise ValueError("仅对 1 至 6 对样本做精确枚举，更大样本请改用随机重采样")
    means = sorted(sum(v) / n for v in product(differences, repeat=n))
    return [means[math.ceil(q * len(means)) - 1] for q in (0.025, 0.975)]


def compare(reports):
    results = []
    for condition in CONDITIONS:
        runs = {(r["controller"], r["seed"]): r for r in reports if r["condition"] == condition}
        for name in ("feedback", "bc", "ppo"):
            sample = [runs[name, seed] for seed in walk.TEST]
            delta = [int(r["passed"]) - int(runs["feedback", r["seed"]]["passed"]) for r in sample]
            complete = [r["com_rmse_m"] for r in sample if r["status"] == "finished"]
            results.append(
                dict(
                    condition=condition,
                    controller=name,
                    passes=sum(r["passed"] for r in sample),
                    starts=len(sample),
                    falls=sum(r["status"] == "fall_proxy" for r in sample),
                    full_runs=len(complete),
                    mean_full_rmse_m=statistics.mean(complete) if complete else None,
                    pass_delta_vs_feedback=statistics.mean(delta),
                    paired_interval_95=paired_interval(delta),
                )
            )
    return results


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def write_steps(path, episodes):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=episodes[0][0].keys())
        writer.writeheader()
        for rows in episodes:
            writer.writerows(rows)


def replay(path, out):
    """Reintegrate the model from the frozen policy. Do not fit or read other runs."""
    case = json.loads(path.read_text(encoding="utf-8"))
    if case["model"] != MODEL:
        raise ValueError("模型或判据版本不符，请切到生成清单的版本")
    policy = walk.Policy(**case["policy"])
    rows, actual = evaluate(policy, case["seed"], "delayed")
    expected = case["expected"]
    for field, value in actual.items():
        if isinstance(value, float):
            matched = math.isclose(value, expected[field], abs_tol=1e-10, rel_tol=1e-9)
        else:
            matched = value == expected[field]
        if not matched:
            raise ValueError(f"复跑结果不一致 {field} = {value!r}")
    fixed_rows, fixed = evaluate(policy, case["seed"], "repaired")
    if actual["passed"] or not fixed["passed"]:
        raise ValueError("未重现预期的失败和修复")
    write_steps(out / "replay.csv", [rows, fixed_rows])
    save_json(out / "replay.json", [actual, fixed])
    print(
        f"复现 {policy.name} seed={case['seed']}，故障判定于 {actual['decision_s']:.2f} s，"
        f"质心 RMSE {actual['com_rmse_m']:.5f} → {fixed['com_rmse_m']:.5f} m"
    )


def projects(out):
    bc = walk.fit_bc()
    policies = (walk.FEEDBACK, bc, walk.fit_ppo(bc))
    pilot = [evaluate(p, s, c)[1] for p in policies for s in walk.PILOT for c in CONDITIONS]
    reports, episodes = [], []
    case = None
    for seed in walk.TEST:
        for policy in policies:
            for condition in CONDITIONS:
                rows, report = evaluate(policy, seed, condition)
                episodes.append(rows)
                reports.append(report)
                if condition == "delayed" and not report["passed"] and case is None:
                    case = dict(model=MODEL, seed=seed, policy=asdict(policy), expected=report)
    write_steps(out / "steps.csv", episodes)
    summary = dict(
        model=MODEL,
        python=sys.version.split()[0],
        level="T3",
        train=walk.TRAIN,
        pilot=walk.PILOT,
        test=walk.TEST,
        policies=[asdict(p) for p in policies],
        budget=dict(
            expert_episodes=len(walk.TRAIN),
            ppo_episodes=walk.PPO_BATCHES * len(walk.TRAIN),
            max_steps_per_episode=walk.STEPS,
            ppo_exploration_seed=123,
        ),
        pilot_runs=pilot,
        runs=reports,
        comparisons=compare(reports),
    )
    save_json(out / "summary.json", summary)
    for row in summary["comparisons"]:
        mean = row["mean_full_rmse_m"]
        error = "无完整回合" if mean is None else f"完整回合质心 RMSE 均值 {mean:.5f} m"
        print(
            f"{row['controller']:8} {row['condition']:9} 通过 {row['passes']}/{row['starts']} "
            f"提前中止 {row['falls']}  {error}"
        )
    if case is None:
        raise RuntimeError("故障未触发，请检查输入和失败判据")
    save_json(out / "failure.json", case)

    # A failed base must never be teleported into manipulation range.
    tasks = []
    for command in COMMANDS:
        fixed = run_task([walk.GOAL], command=command)
        tasks.append(dict(mode="fixed", fault="none", **fixed))
        for fault in ("none", "once", "misplace", "always"):
            rows, report = evaluate(walk.FEEDBACK, walk.TEST[0], "nominal")
            if not report["passed"]:
                raise RuntimeError("基座未通过行走验收，中止取放")
            task = run_task([r["x_m"] for r in rows], command=command, fault=fault, dt=walk.DT)
            tasks.append(dict(mode="mobile", fault=fault, base=report, **task))
    save_json(out / "tasks.json", tasks)
    if any(t["success"] != (t["fault"] != "always") for t in tasks):
        raise RuntimeError("取放或恢复结果与预期不一致")
    if any(r["passed"] != (r["condition"] != "delayed") for r in reports):
        raise RuntimeError("回归偏离预期，请检查 summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/roadmap"), help="输出目录")
    parser.add_argument("--replay", type=Path, help="单独复跑指定的 failure.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.replay:
        replay(args.replay, args.out)
    else:
        projects(args.out)


if __name__ == "__main__":
    main()
