---
type: entity
tags: [software, simulation, physics-engine, gpu, mujoco, mujoco-warp, warp, deepmind, nvidia]
status: complete
updated: 2026-12-23
related:
  - ./paper-lagrange.md
  - ./nvidia-warp.md
  - ./newton-physics.md
  - ./mujoco.md
  - ./mujoco-mjx.md
  - ./mujoco-playground.md
  - ./mjlab.md
  - ./brax.md
  - ./isaac-lab.md
  - ../queries/simulator-selection-guide.md
  - ../overview/robot-training-stack-layers-technology-map.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/repos/mujoco-warp-primary-audit-20261208.md
sources:
  - ../../sources/papers/hybrid-analytic-differentiability-arxiv-2612-29429.md
  - ../../sources/repos/mujoco-warp-primary-audit-20261208.md
  - ../../sources/repos/mujoco-warp.md
  - ../../sources/repos/nvidia-warp.md
  - ../../sources/repos/newton-physics.md
  - ../../sources/repos/mjlab.md
summary: "MuJoCo Warp（MJWarp，PyPI：mujoco-warp）是 DeepMind 与 NVIDIA 在 NVIDIA Warp 上实现的 GPU 高吞吐 MuJoCo，作为 Newton 的主要刚体后端；多数场景可当 CPU MuJoCo 的 drop-in。公开开发版本为部分配置提供可选步进反传。"
code: https://github.com/google-deepmind/mujoco_warp
---

# MuJoCo Warp（MJWarp）

**MuJoCo Warp**（常写作 **MJWarp**）是 Google DeepMind 与 NVIDIA **作为 [Newton](./newton-physics.md) 的一部分** 共同维护的 **GPU 高吞吐 MuJoCo 实现**：计算写在 [NVIDIA Warp](./nvidia-warp.md) 上，资产与 API 尽量对齐经典 [MuJoCo](./mujoco.md)。包名 **`mujoco-warp`**。代码 Apache-2.0。

## 一句话定义

**把 MuJoCo 刚体步进搬到 NVIDIA GPU 上的执行后端**——快仿真要 GPU；CPU 只适合开发与调试。它不等于 [MJX-JAX](./mujoco-mjx.md)，也不是 RL 环境框架；MJX-Warp 会通过 MJX 接口调用 Warp 后端。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MJWarp | MuJoCo Warp | 本页：Warp/CUDA 上的 MuJoCo 实现 |
| MJX | MuJoCo XLA | 两种实现中，JAX 后端才支持自动微分 |
| MJCF | MuJoCo XML Format | 模型与场景描述；MJWarp 尽量 drop-in |
| PGS | Projected Gauss–Seidel | CPU MuJoCo 求解器之一；MJWarp **尚未支持** |
| AD | Automatic Differentiation | 公开开发版本包含可选步进反传，支持范围需按版本核对 |
| RL | Reinforcement Learning | 上层经 Playground / mjlab / Isaac Lab 使用本后端 |

## 为什么重要

- **MuJoCo 资产的 GPU 批量入口**：已有 MJCF / Menagerie 模型时，不必先迁 PhysX 或重写 JAX，就能走 NVIDIA GPU 吞吐。
- **Newton 的默认刚体后端**：Newton 的 `MuJoCo` 求解器就是本实现；Isaac Lab `feature/newton` 的 `newton_mjwarp` preset 也落在这里。
- **两条上层栈已经接好**：JAX 走 [MJX](./mujoco-mjx.md) + [MuJoCo Playground](./mujoco-playground.md)；PyTorch 走 [mjlab](./mjlab.md) 或 Isaac Lab `feature/newton`。

## 核心原理

| 概念 | 说明 |
|------|------|
| **定位** | 多数情况可当 CPU MuJoCo 的 **drop-in**；缺口见下表，不要假设 1:1 |
| **计算** | [Warp](./nvidia-warp.md) kernel；目标硬件是 **NVIDIA GPU** |
| **引擎层** | 被 [Newton](./newton-physics.md) 收成可插拔 `Solver`；也可单独 `pip install mujoco-warp` |
| **渲染** | 批量 GPU 光线追踪：多世界多相机；网格 / 纹理 / heightfield / Flex / 高斯溅射 / 光照阴影 |
| **可微** | 公开开发提交已有可选 `wp.Tape` 步进反传；不能外推到全部模型或已安装 PyPI 版本。见[混合解析微分](./paper-hybrid-analytic-differentiability.md) |

相对 CPU MuJoCo 的功能覆盖例（固定开发树 README；核对时应以拟安装版本的官方特性表为准）：

| 类别 | 缺口 |
|------|------|
| Integrator | `IMPLICITFAST` midpoint **不支持** |
| Solver | `PGS` 尚未支持；`noslip` 在 `discrete` 积分器路径不支持 |
| Actuator / Sensors | `PLUGIN` **尚未支持** |
| Flex | 实验性，未全实现 / 未优化 |

```mermaid
flowchart TB
  MJCF[MJCF / Menagerie] --> MJW[MuJoCo Warp]
  WP[NVIDIA Warp] --> MJW
  MJW --> NW[Newton Solver]
  MJW --> LAB[mjlab / Isaac Lab feature/newton]
  MJX[MuJoCo MJX] --> PG[MuJoCo Playground]
  MJW -.->|JAX 接入经 MJX| PG
```

## 源码运行时序图

以下时序图核对自 `google-deepmind/mujoco_warp`（`main` 分支）CLI 入口、数据搬运、CUDA Graph unroll 与核心物理步进管线：

- [`pyproject.toml`](https://github.com/google-deepmind/mujoco_warp/blob/main/pyproject.toml)（CLI 脚本：`mjwarp-testspeed`、`mjwarp-viewer`、`mjwarp-record`）
- [`mujoco_warp/testspeed.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/testspeed.py) & [`mujoco_warp/viewer.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/viewer.py)
- [`mujoco_warp/_src/cli.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/cli.py)（`init_structs` / `unroll`）
- [`mujoco_warp/_src/io.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/io.py)（`put_model` / `put_data` / `make_data` / `get_data_into`）
- [`mujoco_warp/_src/forward.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/forward.py)（`step` / `step1` / `step2` / `forward` / `_forward` / `_advance`）

```mermaid
sequenceDiagram
    autonumber
    actor User as 开发者/基准运行器
    participant CLI as testspeed.py / viewer.py<br/>_main()
    participant CUtil as _src/cli.py<br/>init_structs / unroll
    participant IO as _src/io.py<br/>put_model / put_data
    participant Fwd as _src/forward.py<br/>mjw.step / _forward
    participant Sub as 子模块<br/>collision_driver / constraint / solver
    participant WP as NVIDIA Warp<br/>ScopedCapture / CUDA Graph

    User->>CLI: mjwarp-testspeed / mjwarp-viewer (指定 MJCF)
    CLI->>CUtil: cli.init_structs(mjw.step, mjm)
    CUtil->>IO: mjw.put_model(mjm) + mjw.put_data(mjm, mjd, nworld=...)
    IO-->>CUtil: 设备端 Model (m) + 批处理 Data (d)
    CLI->>CUtil: cli.unroll(mjw.step, m, d, rc, callback, ctrls)

    CUtil->>WP: with wp.ScopedCapture(): mjw.step(m, d)
    WP->>Fwd: forward(m, d) -> _forward(m, d)
    Fwd->>Sub: fwd_position(): fwd_kinematics() -> collision_driver.collision() -> constraint.make_constraint()
    Fwd->>Sub: sensor.sensor_pos() -> fwd_velocity() -> sensor.sensor_vel()
    opt m.callback.control
        Fwd->>Fwd: m.callback.control(m, d)
    end
    Fwd->>Sub: fwd_actuation() -> fwd_acceleration() -> solver.solve() -> sensor.sensor_acc()
    Fwd->>Fwd: 积分器 euler / rungekutta4 / implicit / discrete -> _advance(m, d, qacc)
    WP-->>CUtil: capture.graph

    loop NSTEP 步仿真展开
        CUtil->>WP: wp.capture_launch(graph) + wp.synchronize()
        opt viewer 模式回读渲染
            CLI->>IO: mjw.get_data_into(mjd, mjm, d)
        end
    end
```

> 仓库同时在 `mujoco_warp/_src/forward.py` 提供两阶段步进 `step1(m, d)`（控制回调前位置/速度/传感器）与 `step2(m, d)`（注入控制后驱动/求解/积分），供上层控制器在单步内写入 `d.ctrl`。

## 工程实践

独立包的验证起点是官方 Unitree G1 基准示例，再用同一个 MJCF 小批量复核 CPU 参考和 CUDA 输出。区分首次编译、稳态步进、渲染与总训练吞吐；前两者不是同一个指标。独立 MJWarp 使用 `put_model`、`put_data` 和 `step`；本地 viewer 或录制工具需另装 `viewer` extra。

| 步骤 | 做法 |
|------|------|
| 安装 | `pip install mujoco-warp`；开发用 `uv sync --all-extras` |
| 冒烟 | `python benchmarks/run.py -f unitree_g1_flat --view` |
| 教程 | [Colab tutorial](https://colab.research.google.com/github/google-deepmind/mujoco_warp/blob/main/notebooks/tutorial.ipynb) |
| 场景 | `unitree_g1_flat` / `g1_hfield`、`myoarm`、`aloha_*`、`three_humanoids`、`cloth` |
| 剖析 | `mjwarp-testspeed ... --event_trace` |
| 夜间基准 | <https://google-deepmind.github.io/mujoco_warp/nightly/> |
| JAX 训练 | [MJX](./mujoco-mjx.md) + [Playground](./mujoco-playground.md)（官方推荐入口，不是直接 `import mujoco_warp` 写 JAX） |
| PyTorch 训练 | [mjlab](./mjlab.md) 直接铺 manager API；或 [Isaac Lab](./isaac-lab.md) `feature/newton` 经 Newton |

## 局限与风险

- **误区：「GPU MuJoCo = 可微 MuJoCo」。** 不能仅凭 GPU 后端或其他求解器的示例推断可微性。公开开发提交注册了 `step_backward`，但刚体分支要求独立输出、Newton 求解器和受支持的积分器、接触与执行器配置。
- **误区：「换成 MJWarp 就能保留全部 CPU 特性」。** 比对所选版本的积分器、求解器、插件和 Flex 特性表；已有软体或渲染示例不等于所有 Flex 组合都支持。缺所需实现时改模型或回到 CPU [MuJoCo](./mujoco.md)。
- **误区：「用 JAX 包裹就能对 Warp 仿真求梯度」。** MJX-Warp 经 JAX 调用并不提供动力学自动微分；需梯度时核对 MJX-JAX 及其模型特性支持。
- **硬件**：有意义的速度依赖 NVIDIA GPU；CPU 仅调试。macOS 受 [Warp](./nvidia-warp.md) 限制（无 Metal）。
- **不是 RL 框架**：没有 observation / reward manager。缺 API 时选 [mjlab](./mjlab.md) 或 Playground，而不是在本库上自搭训练循环。

## 关联页面

- [Lagrange](./paper-lagrange.md) — 在 MuJoCo Warp 上编译多拓扑场景，为各桶分配独立接触池，并在采样边界按需扩容。

- [混合解析可微物理仿真](./paper-hybrid-analytic-differentiability.md)：在同一世界的正向解处重建 Hessian 做约束伴随，再结合核自动微分和解析 VJP；入口及限制按公开提交静态核对。

- [Model Predictive Path Integral (MPPI)](../methods/mppi.md) — GPU 批量 rollout 可作为采样式预测控制的候选计算后端，需实测模型延迟和接触误差；此关系不依赖可选的 Warp 步进反传。

- [NVIDIA Warp](./nvidia-warp.md) — 计算底座；`warp.sim` 已弃用
- [Newton Physics](./newton-physics.md) — 以本实现为主要刚体后端的多求解器引擎
- [MuJoCo](./mujoco.md) — CPU 参考实现与接触建模标杆
- [MuJoCo MJX](./mujoco-mjx.md) — JAX 兄弟后端（可微 / 批量）
- [MuJoCo Playground](./mujoco-playground.md) — JAX 任务入口（经 MJX）
- [mjlab](./mjlab.md) — Isaac Lab API 直接铺在本后端上
- [Brax](./brax.md) — README 把新物理导向 MJX / 本页
- [Isaac Lab](./isaac-lab.md) — `feature/newton` / `newton_mjwarp`
- [仿真器选型指南](../queries/simulator-selection-guide.md)
- [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)

## 参考来源

- [一手资料核对记录](../../sources/repos/mujoco-warp-primary-audit-20261208.md)

- [mujoco_warp 仓库归档](../../sources/repos/mujoco-warp.md)
- [NVIDIA/warp 仓库归档](../../sources/repos/nvidia-warp.md)
- [newton-physics 仓库归档](../../sources/repos/newton-physics.md)
- [mjlab 仓库归档](../../sources/repos/mjlab.md)

## 推荐继续阅读

- [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
- [MuJoCo 文档：MJWarp](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
- [Nightly 基准](https://google-deepmind.github.io/mujoco_warp/nightly/)
- [Colab tutorial](https://colab.research.google.com/github/google-deepmind/mujoco_warp/blob/main/notebooks/tutorial.ipynb)
