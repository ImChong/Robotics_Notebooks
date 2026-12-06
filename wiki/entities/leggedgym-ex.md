---
type: entity
tags: [repo, quadruped, legged-gym, amp, deepmimic, multi-simulator, eth, booster]
status: complete
updated: 2026-12-06
summary: "lupinjia/LeggedGym-Ex 扩展 legged_gym 至 IsaacGym / Genesis / IsaacLab(IsaacSim) 三后端，集成 AMP、DeepMimic、DreamWaQ、CTS、CaT 与 Warp 深度渲染，覆盖 Go2、G1、K1、TRON1 等机型。"
original: ../../sources/repos/leggedgym_ex.md
related:
  - ./legged-gym.md
  - ../methods/amp-reward.md
  - ../methods/deepmimic.md
  - ./isaac-lab.md
  - ./nvidia-warp.md
sources:
  - ../../sources/repos/leggedgym_ex.md
---

# LeggedGym-Ex

## 一句话定义

**LeggedGym-Ex**（<https://github.com/lupinjia/LeggedGym-Ex>）是在 [legged_gym](./legged-gym.md) 范式上构建的多仿真后端足式 RL 训练框架（BSD-3-Clause，`v0.4.0`），支持 **IsaacGym、Genesis 与 IsaacSim（IsaacLab）**，并集成 **AMP、DeepMimic、DreamWaQ、CTS、CaT** 等算法与 [Warp](./nvidia-warp.md) 深度图像渲染，覆盖 **Unitree Go2 / G1、Booster K1 与 TRON1** 等机型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 风格先验与任务奖励融合的模仿学习 |
| CTS | Concurrent Teacher-Student | 同步训练特权教师与历史学生策略（`go2_cts` / `k1_cts_amp`） |
| CaT | Constraints as Terminations | 将物理安全约束转化为终止条件的足式 RL 方法 |
| RL | Reinforcement Learning | 基于内置定制 `rsl_rl` 的 PPO 训练栈 |
| Sim2Real | Simulation to Real | 域随机化、显式估计器与多仿真器交叉验证 |

## 为什么重要

- **三仿真器统一环境配置**：同一套 `LeggedRobot` / `LeggedRobotCfg` 接口可在 IsaacGym（高吞吐）、Genesis（物理/软体扩展）与 IsaacLab（高精度渲染）间切换，方便验证同一策略或重定向参考轨迹在不同物理后端下的可迁移性。
- **足式 RL 论文方法集合**：将 Walk These Ways（`go2_wtw`）、Explicit Estimator（`go2_ee` / `tron1pf_ee`）、DreamWaQ（`go2_dreamwaq`）、CaT（`go2_cat`）、CTS（`go2_cts`）、DeepMimic（`g1_deepmimic` / `k1_deepmimic`）与 AMP（`k1_amp`）收纳在同一注册表下，便于横比算法组件。
- **云端容器与深度加速**：提供三后端独立 Dockerfile、`viser` 云端可视化及基于 `nvidia/warp` 的 GPU 深度图渲染加速。

## 核心机制

- **仿真后端动态路由（`legged_gym/__init__.py`）**：包导入时依据 Python 次版本号选择后端——Python 3.6–3.8 固定走 `isaacgym`，Python >= 3.10 要求环境变量 `SIMULATOR` 显式设为 `genesis` 或 `isaaclab`；`BaseTask.__init__` 随后实例化对应 `IsaacGymSimulator`、`GenesisSimulator` 或 `IsaacLabSimulator`。
- **任务继承体系（`legged_gym/envs/`）**：遵循 `BaseTask → LeggedRobot → 专用基类（LeggedRobotTS / EE / CTS / AMP / DreamWaQ / Nav / TSDepth）→ 机型配置`；`envs/__init__.py` 当前注册 Go2（9 项）、K1（5 项）、G1（3 项）、TRON1-PF（2 项）与 TRON1-SF（1 项）任务，而 `go2_sysid` 与 `bipedal_walker` 目前在注册表中处于注释禁用状态。
- **动作延迟与算法配对**：`simulator.step()` 内部维护动作延迟队列与 `decimation` 子步驱动；不同任务变体必须与内置 `rsl_rl/` 中对应的 runner（如 `TS` / `EE` / `CTS` / `AMP`）配对使用。

## 源码运行时序图

入口：`python legged_gym/scripts/train.py --task=<任务名>`（任务名见 `legged_gym/envs/__init__.py` 中的 `task_registry.register`，如 `go2`、`go2_ee`、`k1_amp`）。仿真后端由环境变量 `SIMULATOR` 决定（Python 3.10+ 需设为 `genesis` 或 `isaaclab`；Python 3.6–3.8 为 `isaacgym`），见 `legged_gym/__init__.py`。

```mermaid
sequenceDiagram
    participant User as 用户
    participant Init as legged_gym/__init__.py（SIMULATOR 选择）
    participant Tr as legged_gym/scripts/train.py train()
    participant TR as utils/task_registry.py task_registry
    participant Task as envs/base/legged_robot.py LeggedRobot（如 GO2、Go2EE）
    participant BT as envs/base/base_task.py BaseTask
    participant Sim as simulator/isaacgym_simulator.py（或 genesis / isaaclab）
    participant PPO as rsl_rl OnPolicyRunner（仓内定制版）

    User->>Init: 导入时读取 SIMULATOR
    User->>Tr: python scripts/train.py --task=<name>
    Tr->>TR: make_env(name, args)
    TR->>Task: task_class(cfg=env_cfg, sim_params, sim_device, headless)
    Task->>Task: _parse_cfg()，然后 super().__init__()
    Task->>BT: BaseTask.__init__：按 SIMULATOR 实例化 simulator
    BT->>Sim: IsaacGymSimulator / GenesisSimulator / IsaacLabSimulator(cfg, sim_params, sim_device, headless)
    Task->>Task: _init_buffers()，_prepare_reward_function()
    Tr->>TR: make_alg_runner(env, name, args)
    TR->>PPO: OnPolicyRunner(env, train_cfg, log_dir, device)
    Tr->>Tr: 将机器人 .py 与 _config.py 备份到 log_dir
    Tr->>PPO: learn(max_iterations, init_at_random_ep_len=True)
    loop 每个 rollout 步
        PPO->>Task: step(actions)
        Task->>Task: 校验 actions 形状与 float32；_pre_sim_step(actions)
        Task->>Sim: simulator.step(actions)：_render()，_pre_simulator_step()（动作延迟队列）
        loop 每个 decimation 子步
            Sim->>Sim: _compute_torques(actions)；set_dof_actuation_force_tensor()
            Sim->>Sim: gym.simulate()；refresh_dof_state_tensor()
        end
        Task->>Task: post_physics_step()：simulator.post_physics_step()，update_sensors()
        Task->>Task: check_termination()，compute_reward()，reset_idx()，compute_observations()
        Task-->>PPO: obs_buf, rew_buf, reset_buf, extras
    end
```

图依据：`lupinjia/LeggedGym-Ex@09283fe`（2026-12-06 核对上游仍为该最新提交），读过 `README.md`、`LICENSE`、`pyproject.toml`、`legged_gym/__init__.py`、`legged_gym/envs/__init__.py`、`legged_gym/envs/AGENTS.md` 及上述时序涉及的核心脚本。

## 工程实践

- **环境匹配**：按目标仿真后端安装 `pyproject.toml` 对应可选依赖（`[isaacgym]` 配 Python 3.8 + `torch==2.4.1`、`[genesis]` 配 `genesis-world==1.0.0`、`[isaaclab]` 配 `warp-lang==1.12.0`），或直接使用仓内对应 `Dockerfile.*`。
- **任务与 Runner 配对**：修改观测空间时须同步更新依赖该观测的 `_reward_*`；`reset()` 后如需读取刚体状态，IsaacGym 后端须确保先执行 `simulator.forward()`（见 `envs/AGENTS.md` 提示）。
- **辅助工具**：可配合 `switch_simulator.sh` 切换仿真后端配置，或在无头服务器上使用 `viser` 查看训练可视化；详细安装步骤见官方 ReadTheDocs 文档。

## 局限与风险

- **Python 3.9 空白与依赖绑定**：`legged_gym/__init__.py` 对 `sys.version_info[1] == 9` 未赋值 `SIMULATOR`，直接导入会触发未定义变量错误；同时当前仍使用仓内定制 `rsl_rl/`，README TODO 中的 `latest rsl-rl-lib` 与 `warp-based height query` 尚未完成。
- **未验证任务标记**：`legged_gym/envs/__init__.py` 中 `k1_cts_amp` 与 `go2_ts_depth` 明确标注 `# unvalidated`，`k1_motion_vis` 与 `g1_motion_vis` 仅用于动作可视化而非训练，`go2_sysid` 与 `bipedal_walker` 已注释停用。
- **验证边界**：本次仅基于源码与配置静态通读核对，未运行三套仿真器及真机部署。

## 关联页面

- [对抗运动先验](../methods/amp-reward.md) — 与已有 DeepMimic 链接一起比较动作先验奖励与参考跟踪。
- [legged_gym](./legged-gym.md)
- [AMP_for_hardware](./amp-for-hardware.md)
- [DeepMimic](../methods/deepmimic.md)
- [Isaac Lab](./isaac-lab.md)
- [NVIDIA Warp](./nvidia-warp.md)

## 参考来源

- [LeggedGym-Ex 仓库归档](../../sources/repos/leggedgym_ex.md)（含 2026-12-06 上游状态与一手源码通读核对：`lupinjia/LeggedGym-Ex@09283fe`）

## 推荐继续阅读

- GitHub：<https://github.com/lupinjia/LeggedGym-Ex>
- 官方文档：<https://leggedgym-ex-doc.readthedocs.io/en/latest/>
