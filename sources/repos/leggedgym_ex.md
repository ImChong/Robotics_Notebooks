# LeggedGym-Ex

> 来源归档

- **标题：** LeggedGym-Ex
- **类型：** repo
- **链接：** https://github.com/lupinjia/LeggedGym-Ex
- **文档站：** https://leggedgym-ex-doc.readthedocs.io/en/latest/
- **License：** BSD-3-Clause（Copyright 2024 Yasen Jia）
- **上游状态：** 截至 `2026-12-06` 未归档（`archived: false`），`main` 最新提交 `09283fe`（`2026-08-24`，`fix bugs #34`），`pyproject.toml` 版本 `0.4.0`。
- **入库日期：** 2026-06-08
- **核对日期：** 2026-12-06
- **核对范围：** 2026-12-06 克隆 `lupinjia/LeggedGym-Ex@09283fe` 通读 `README.md`、`LICENSE`、`pyproject.toml`、`legged_gym/__init__.py`、`legged_gym/envs/__init__.py`、`legged_gym/envs/AGENTS.md`，并复核既有源码时序涉及的 `train.py` / `task_registry.py` / `base_task.py` / `legged_robot.py` / `isaacgym_simulator.py`；未运行三套仿真器或真机。
- **通读：** 已完成
- **一句话说明：** `legged_gym` 多仿真器扩展（IsaacGym / Genesis / IsaacSim(IsaacLab)）；集成 AMP、DeepMimic、DreamWaQ、CTS、CaT 等算法与 Warp 深度渲染，覆盖 Go2、G1、Booster K1、TRON1 等机型。
- **沉淀到 wiki：** 是 → [`wiki/entities/leggedgym-ex.md`](../../wiki/entities/leggedgym-ex.md)

## 生态位置与核查要点

- 仿真后端路由（`legged_gym/__init__.py`）：Python 3.6–3.8 自动走 `isaacgym`；Python >= 3.10 须设环境变量 `SIMULATOR=genesis` 或 `SIMULATOR=isaaclab`；Python 3.9 未分支赋值 `SIMULATOR` 会直接报错。
- 任务注册（`legged_gym/envs/__init__.py`）：当前注册 `k1` / `k1_deepmimic` / `k1_motion_vis` / `k1_amp` / `k1_cts_amp`（源码标注 `unvalidated`）、`g1` / `g1_deepmimic` / `g1_motion_vis`、`go2` / `go2_wtw` / `go2_ts` / `go2_ee` / `go2_cts` / `go2_dreamwaq` / `go2_cat` / `go2_ts_depth`（源码标注 `unvalidated`）/ `go2_nav`、`tron1pf` / `tron1pf_ee` / `tron1sf`；`go2_sysid` 与 `bipedal_walker` 已在注册表注释禁用。
- 工程特性：集成 `warp-lang` 加速深度渲染，提供 `Dockerfile.isaacgym` / `Dockerfile.genesis` / `Dockerfile.isaaclab` 与 `viser` 云端可视化；README TODO 中 `warp-based height query` 与 `latest rsl-rl-lib` 仍未勾选完成（当前仍内置定制 `rsl_rl/`）。
