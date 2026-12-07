---
type: entity
tags: [repo, reinforcement-learning, genesis, locomotion, wheel-legged, rsl-rl, sim2sim, independent-maintainer]
status: complete
updated: 2026-12-07
related:
  - ./genesis-sim.md
  - ./rsl-rl.md
  - ../concepts/wheel-legged-biped.md
  - ./tita-rl.md
  - ./isaac-rl-two-wheel-legged-bot.md
  - ./mujoco.md
  - ../tasks/hybrid-locomotion.md
  - ../tasks/locomotion.md
  - ../concepts/domain-randomization.md
  - ../concepts/curriculum-learning.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/wheel_legged_genesis.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
original:
  - ../../sources/repos/wheel_legged_genesis.md
summary: "Albusgive/wheel_legged_genesis：在 Genesis 上用 RSL-RL 训练 CJ-003 双轮足（轮足/点足），含课程与自定义地形，策略可 JIT 导出并迁到 MuJoCo sim2sim。"
---

# wheel_legged_genesis

**wheel_legged_genesis** 是社区仓库 [`Albusgive/wheel_legged_genesis`](https://github.com/Albusgive/wheel_legged_genesis)：在 [Genesis](./genesis-sim.md) 上做 **双轮足** locomotion RL，训练核是仓内 vendored 的 [RSL-RL](./rsl-rl.md)。

## 一句话定义

用 Genesis 并行仿真 + PPO 训练 CJ-003（8 关节：腿 PD + 轮速），再把 JIT 策略搬进 MuJoCo 做 sim2sim；适合不想上 Isaac 全家桶、又要轮腿双足的实验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Genesis | Genesis Embodied AI 仿真器 | 本仓的训练仿真后端 |
| RSL-RL | Robotic Systems Lab RL | `OnPolicyRunner` + PPO，仓内 `rsl_rl/` |
| MJCF | MuJoCo XML | `assets/mjcf/CJ-003/` 与 sim2sim 场景 |
| JIT | Just-In-Time | `wheel_legged_eval.py` 把 actor 存成 `policy.pt` |
| DR | Domain Randomization | v0.0.2 起加入；与课程、自定义地形一起开 |

## 为什么重要

- **Genesis 上少见的轮腿完整示例**：官方 Genesis 教程偏通用刚体；本仓把地形 PNG、课程、手柄遥操和 sim2sim 收成一条可跑流水线。
- **轮足 / 点足对照**：同一 CJ-003 家族提供 wheelfoot 与 pointfoot 两套 MJCF，方便看「有没有轮」对奖励与终止的影响。
- **迁移路径短**：评估脚本直接 `torch.jit.script`；MuJoCo 侧有 Python 与 C++ 两条 `gs2mj`。

## 核心原理

| 项 | 内容 |
|----|------|
| 维护者 | 独立维护者 Albusgive（非 Genesis AI 公司仓；源码核对基线 `@d34f4a1`） |
| 观测 | `num_obs=286`：单帧 28 维（`base_ang_vel` 3 + `projected_gravity` 3 + 6 腿关节 `dof_pos` + 8 关节/轮 `dof_vel` + 8 `actions`）× 10 帧（9 历史 + 当前）+ 6 维指令（无 `privileged_obs`） |
| 动作 | 8 DoF：`left/right_{hip,thigh,calf}` 位置 PD（`joint_action_scale=0.5`, `kp=30`, `kv=0.8`, `safe_force=25` Nm）+ 左右轮速（`wheel_action_scale=10`, `kv=1.0`, `safe_force=6` Nm） |
| 频率与延迟 | `dt=0.01`（100 Hz，5 substeps，Newton 求解器），`simulate_action_latency=True`（1 步延迟） |
| 课程与高速耦合 | `high_speed=True` 对 \(|v_x|\) 与 \(|\omega|\) 做反比采样限制，高角速度下收窄 `tsk` 与左右腿长差；`survive_ratio > 0.5` 时按动态误差阈值扩缩速度范围 |
| 终止与地形 | 俯仰/滚转超阈（`survive_ratio > 0.8` 时从 20° 放宽到 60°）或 `base/thigh/calf` 触地重置；`survive_ratio > 0.9` 后将 15% 环境复活至 `agent_train_gym` 坡道/崎岖地形 PNG |
| 交互 | 手柄/键盘改 \(v_x, v_y, \omega\)、左右腿长、`tsk`（铁山靠）与重置；MJCF `CJ-003-wheelfoot.xml` 含闭链腿杆 `<equality><connect>` |

```mermaid
flowchart LR
  A[CJ-003 URDF/MJCF] --> B[Genesis WheelLeggedEnv]
  B --> C[RSL-RL OnPolicyRunner]
  C --> D[logs/model_*.pt]
  D --> E[JIT policy.pt]
  E --> F[MuJoCo gs2mj.py / C++]
```

## 源码运行时序图

入口：训练 `python locomotion/wheel_legged_train.py`（或 `pdm run locomotion/wheel_legged_train.py`）；评估与 JIT 导出 `python locomotion/wheel_legged_eval.py`；MuJoCo sim2sim `cd sim2sim && python gs2mj.py`（C++ 入口为 `sim2sim/cpp/gs2mj`）。

```mermaid
sequenceDiagram
  autonumber
  participant Tr as wheel_legged_train.py
  participant Env as WheelLeggedEnv
  participant Run as OnPolicyRunner + PPO
  participant Ev as wheel_legged_eval.py
  participant MJ as sim2sim gs2mj.py + MuJoCo

  Tr->>Env: gs.init 后加载地形 PNG 与 CJ-003 URDF 构建并行场景
  Tr->>Tr: 序列化配置至 logs/exp_name/cfgs.pkl
  Tr->>Run: 实例化 OnPolicyRunner 并调用 runner.learn
  loop 每次迭代采集 25 步并更新 PPO
    Run->>Env: alg.act 后执行 env.step 下发腿 PD 与轮速并步进 scene.step
    Env-->>Run: 返回历史拼接观测、课程奖励与重置标记
    Run->>Run: alg.compute_returns 与 alg.update 并保存 model_*.pt
  end
  Ev->>Env: 读取 cfgs.pkl 构建单环境评估实例
  Ev->>Ev: runner.load 载入权重并 torch.jit.script 导出 policy.pt
  loop 评估遥操循环
    Ev->>Env: 加载 policy.pt 推理动作并注入 gamepad 指令后 env.step
  end
  MJ->>MJ: 加载 scence.xml、cfgs.pkl 与 policy.pt
  loop MuJoCo 100 Hz 控制循环
    MJ->>MJ: 读取传感器拼接历史观测，推理后写入 d.ctrl 并执行 5 次 mj_step
  end
```

图依据：`Albusgive/wheel_legged_genesis@d34f4a1`（2026-12-07 核对），通读 `README.md`、`locomotion/wheel_legged_train.py`、`locomotion/wheel_legged_eval.py`、`locomotion/wheel_legged_env.py`、`rsl_rl/rsl_rl/runners/on_policy_runner.py`、`rsl_rl/rsl_rl/algorithms/ppo.py`、`sim2sim/README.md`、`sim2sim/gs2mj.py` 与 `sim2sim/cpp/gs2mj.cpp`；未下载/加载预训练权重，未运行 Genesis 训练或 MuJoCo 仿真。

## 工程实践

1. **不要** `pip install genesis-world==0.2.1`；按 README 从 Genesis **main** 本地安装（API 已变）。NVIDIA 用 `gpu`/`cuda` backend，AMD 用 `vulkan`。
2. 建议 `pdm install`；或手动装 `tensorboard`/`pygame`/`opencv-python` 并 `cd rsl_rl && pip install -e .` 后跑 `python locomotion/wheel_legged_train.py`（默认 `num_envs=8192`、`num_steps_per_env=25`、`max_iterations=30000`，ELU MLP `[512, 512, 256, 128]`）。
3. 评估与导出：`python locomotion/wheel_legged_eval.py`（默认 `--exp_name wheel-legged-walking`，读 `logs/<exp>/cfgs.pkl` 并 `torch.jit.script` 导出 `policy.pt`）；点足对照走 `point_foot_loc/point_foot_train.py`（6 DoF / 168 维观测）。仓库 `logs/wheel-legged-walking-v0.3.2/` 已附带预训练权重与 `policy.pt` 快照。
4. sim2sim：先修改 `sim2sim/scence.xml` 里硬编码的本机绝对路径（hfield PNG 与 `CJ-003-wheelfoot.xml`）；Python 入口为 `cd sim2sim && python gs2mj.py`，C++ 入口为 `sim2sim/cpp/gs2mj`（需 libtorch + 系统 MuJoCo + 手柄），另有 `onnx/pt2onnx.py` 与 `sim2sim/obs_data/state_observer.py`（两帧 MLP 线速度估计实验）。
5. 优先用 **release tag**，README 写明 `main` 不一定稳。入库时最新叙述到 **v0.0.7**（`logs/` 已演进至 `v0.3.2`）。

## 局限与风险

- **开源状态：已开源**（MIT）；训练、评估、sim2sim 入口齐全。
- **sim2sim 接口版本漂移**：源码核对显示 `sim2sim/gs2mj.py`、`sim2sim/cpp/include/sim_cfg.h` 与 `onnx/pt2onnx.py`（174 维）仍沿用早期 6 DoF / 4 指令（`dof_names`）接口，且 `CJ-003-wheelfoot.xml` 轮端 `kv=5`、腿 `forcerange=±20` 与 `locomotion/wheel_legged_train.py`（8 DoF / 286 维、`joint_names`、`wheel_kv=1.0`、`safe_force=25/6`）不一致；跑最新 `v0.3.2` 策略需同步对齐。
- **无官方真机包**：停在 MuJoCo；外力干扰（`wheel_legged_env.py` 中仍为 `#外部力 TODO`）与高速控制仍在 TODO。
- **最后推送 2025-07-10**：Genesis API 继续变时要自己跟；不要假设 pip 轮子能直接装。
- **个人维护**：与 [tita_rl](./tita-rl.md) / Flamingo 的厂商或实验室栈相比，硬件口径和 sim2real 证据更弱。

## 关联页面

- [轮腿双足](../concepts/wheel-legged-biped.md)
- [Genesis](./genesis-sim.md)
- [RSL-RL](./rsl-rl.md)
- [MuJoCo](./mujoco.md)
- [tita_rl](./tita-rl.md)
- [Isaac-RL-Two-wheel-Legged-Bot](./isaac-rl-two-wheel-legged-bot.md)
- [Domain Randomization](../concepts/domain-randomization.md)
- [Curriculum Learning](../concepts/curriculum-learning.md)
- [Hybrid Locomotion](../tasks/hybrid-locomotion.md)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — RSL-RL 训练路径中的策略更新与并行采样可沿 PPO 方法页核对。

## 参考来源

- [sources/repos/wheel_legged_genesis.md](../../sources/repos/wheel_legged_genesis.md)
- 上游：<https://github.com/Albusgive/wheel_legged_genesis>

## 推荐继续阅读

- Genesis 仓库：<https://github.com/Genesis-Embodied-AI/Genesis>
- 作者 B 站演示（README 第一条）：<https://www.bilibili.com/video/BV14eKKeiEJB/>
