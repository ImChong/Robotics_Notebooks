---
type: entity
tags: [software, simulation, mujoco, jax, reinforcement-learning, deepmind, gpu]
status: complete
date: 2026-05-18
updated: 2026-12-08
related:
  - ./mujoco.md
  - ./mujoco-warp.md
  - ./nvidia-warp.md
  - ./brax.md
  - ./dm-control.md
  - ../methods/reinforcement-learning.md
  - ../queries/simulator-selection-guide.md
original:
  - ../../sources/repos/mujoco-mjx-primary-audit-20261208.md
sources:
  - ../../sources/repos/mujoco-mjx-primary-audit-20261208.md
  - ../../sources/repos/mujoco-mjx.md
  - ../../sources/sites/mujoco-mjx-readthedocs.md
summary: "MuJoCo MJX 是 MuJoCo 的 XLA 仿真接口：MJX-JAX 支持自动微分，MJX-Warp 面向 NVIDIA GPU 接触密集的批量仿真，两种实现的功能覆盖不同。"
---

# MuJoCo MJX（MuJoCo XLA）

**MuJoCo MJX**（MuJoCo XLA）通过 `mujoco-mjx` 分发，以 `from mujoco import mjx` 导入。官方用户文档区分纯 JAX 后端（MJX-JAX）与 NVIDIA Warp 后端（MJX-Warp）；共同入口不意味着功能、梯度或性能相同。

## 一句话定义

用 JAX/XLA 接口做批量 MuJoCo rollout；需要自动微分时选 MJX-JAX，需要 NVIDIA GPU 接触吞吐时按模型评估 MJX-Warp。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| MJX | MuJoCo XLA | 批量接口，自动微分仅指 MJX-JAX |
| JAX | JAX | 支持自动微分与 XLA 编译的数值计算库 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| API | Application Programming Interface | 应用程序编程接口 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| CPU | Central Processing Unit | 中央处理器 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |

## 为什么重要

- **并行 RL 与 Sim2Sim**：把机器人学习任务从「单进程 CPU 步进」扩展到 **成千上万并行环境**，墙钟吞吐接近 Isaac 类 GPU 仿真栈的量级讨论语境（具体上限依赖模型、接触密度与硬件）。
- **可微控制与优化**：与基于梯度的轨迹优化、系统辨识、可微渲染管线等研究方向的 **工具链位置** 一致。
- **版本耦合清晰**：`mujoco-mjx` 的 `major.minor.micro` **跟随 MuJoCo 发行版**；同主版本的补丁可用 `.postN` 区分，降低「仿真 DLL 与 Python 绑定版本漂移」的心智负担。

## 核心原理

| 概念 | 说明 |
|------|------|
| **安装入口** | `pip install mujoco-mjx`（仓库 README 推荐路径） |
| **导入方式** | `from mujoco import mjx`，与 `mujoco` Python 包协同演进 |
| **功能完备度** | 官方文档维护 **feature parity** 列表：部分传感器、求解路径或边缘特性可能与 C MuJoCo **不等价** |
| **教程** | 主仓 `mjx/tutorial.ipynb`（Colab 徽章链到训练示例） |

## 工程实践

从 MJCF 建立 `MjModel`，调用 `mjx.put_model`、`mjx.make_data` 和 `mjx.step`。使用 Warp 时安装 `mujoco-mjx[warp]`，为模型与数据明确选择 `impl="warp"`，按全体环境的最大接触数设置 `naconmax`、按单个环境的最大约束数设置 `njmax`。批量中只重置完成的环境，用 `data.where(done, reset_data)`；Warp 接触观测优先使用接触传感器，不依赖私有缓冲区。对接触容量溢出、JIT 启动、稳态吞吐及所需梯度分别验收。

## 常见误区或局限

- **误区：「MJX = 把旧脚本原封不动加速」。** 需要按 JAX 习惯改写 **批量维度**、**纯函数** 与 **设备放置**；并核对 **不支持特性** 是否命中你的 MJCF。
- **误区：「有了 MJX 就不学 MuJoCo C API」。** 资产建模、调试与许多基准仍以 **MJCF / `mujoco` Python 绑定** 为中心；MJX 是 **执行后端之一**。
- **局限**：生态与第三方包对 MJX 的 **默认测试覆盖** 仍少于经典 CPU 路径；新特性落地节奏以 DeepMind 发布为准。
- **独立 MJWarp 与 MJX-Warp 不是同一 Python 接口**：可以直接使用 [MuJoCo Warp](./mujoco-warp.md)，也可以经 MJX 的 Warp 实现接入 JAX 训练代码；二者均不能据此获得对仿真动力学的自动微分。

## 关联页面

- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md) — 批量或可微 rollout 若用于轨迹求解，需按实际后端核对梯度、接触和 feature parity，不能只凭 JAX 接口推断能力。

- [MuJoCo（物理引擎）](./mujoco.md) — 设计哲学、接触模型与学术基准语境
- [MuJoCo Warp](./mujoco-warp.md) — Warp/CUDA 兄弟后端（Newton / mjlab）
- [Brax](./brax.md) — JAX 侧 RL 训练算法与 README 中的 **Playground + training** 推荐组合
- [dm_control](./dm-control.md) — 经典 MuJoCo Python 基准栈（CPU 路径为主）
- [仿真器选型指南（Query）](../queries/simulator-selection-guide.md) — 与 Isaac Lab、Genesis 并列讨论时的定位
- [Reinforcement Learning](../methods/reinforcement-learning.md) — 大规模采样算法侧上下文

## 推荐继续阅读

- 官方文档：[MJX — MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/mjx.html)
- 源码与教程入口：[google-deepmind/mujoco `mjx/`](https://github.com/google-deepmind/mujoco/tree/main/mjx)

## 源码运行时序图

入口：`from mujoco import mjx`，随后 `mjx.put_model(m)`、`mjx.put_data(m, d)`，并用 `mjx.step(mx, dx)` 推进一步（公共 API 见 `mjx/mujoco/mjx/__init__.py`）

```mermaid
sequenceDiagram
    participant USR as 用户代码 from mujoco import mjx
    participant IO as mjx/_src/io.py put_model 与 put_data
    participant FWD as mjx/_src/forward.py step 与 forward
    participant SEN as mjx/_src/sensor.py
    participant SOL as mjx/_src/solver.py solve
    participant WRP as mjx/warp 后端（可选，依赖 warp-lang）

    USR->>IO: put_model(m, device, impl)
    IO->>IO: _resolve_impl_and_device，按 impl 选择 JAX、WARP 或 CPP 实现
    IO-->>USR: 返回 mjx.Model
    USR->>IO: put_data(m, d, device, impl)
    IO-->>USR: 返回 mjx.Data
    USR->>FWD: step(m, d)
    alt 模型与数据都是 WARP 实现且 warp 已安装
        FWD->>WRP: mjxw_forward.step(m, d)
        WRP-->>USR: 返回新的 d
    else JAX 实现
        FWD->>FWD: forward(m, d)
        FWD->>FWD: fwd_position、fwd_velocity、fwd_actuation、fwd_acceleration
        FWD->>SEN: sensor_pos 与 sensor_vel
        alt 存在约束雅可比 efc_J
            FWD->>SOL: solve(m, d) 求解约束加速度
            FWD->>SEN: sensor_acc
        else 无约束
            FWD->>FWD: qacc 取 qacc_smooth
        end
        alt opt.integrator 为 EULER
            FWD->>FWD: euler(m, d)
        else RK4
            FWD->>FWD: rungekutta4(m, d)
        else IMPLICITFAST
            FWD->>FWD: implicit(m, d)
        end
        FWD-->>USR: 返回新的 d
    end
```

图依据：google-deepmind/mujoco@79ca367，读过 `mjx/README.md`、`mjx/mujoco/mjx/__init__.py`（公共导出）、`mjx/mujoco/mjx/_src/forward.py`（`forward`、`step` 的分支与积分器选择）、`mjx/mujoco/mjx/_src/io.py`（`put_model` 的后端分派与 `_resolve_impl_and_device` 的签名）；`put_data`、`solver.solve`、`sensor` 仅依据导出与调用关系，未逐行通读；未运行代码。

## 参考来源

- [一手资料核对记录](../../sources/repos/mujoco-mjx-primary-audit-20261208.md)

- [mujoco-mjx（仓库归档）](../../sources/repos/mujoco-mjx.md)
- [MuJoCo 文档：MJX（readthedocs 归档）](../../sources/sites/mujoco-mjx-readthedocs.md)
- 源码核对（2026-11-02）：google-deepmind/mujoco@79ca367，读过 `mjx/README.md`、`mjx/mujoco/mjx/__init__.py`、`mjx/mujoco/mjx/_src/forward.py`、`mjx/mujoco/mjx/_src/io.py`；时序图依据以上文件，未运行代码。
