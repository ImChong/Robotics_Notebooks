---
type: entity
status: complete
project_id: repo-tud-amr-m3p2i-aip
updated: '2026-12-10'
tags:
- repo
- github
summary: tud-amr/m3p2i-aip 的仓库级技术档案；结合主动推理符号规划与 Isaac Gym 并行多模态 MPPI（M3P2I）的反应式任务与运动规划（TAMP）开源实现。
code: https://github.com/tud-amr/m3p2i-aip
repository_owner: tud-amr
original:
- ../../sources/repos/repo-tud-amr-m3p2i-aip.md
sources:
- ../../sources/repos/repo-tud-amr-m3p2i-aip.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# m3p2i-aip 仓库详情 | tud-amr/m3p2i-aip

## 一句话定义

`tud-amr/m3p2i-aip` 是 IEEE RA-L 2024 论文《Multi-Modal MPPI and Active Inference for Reactive Task and Motion Planning》的官方实现，融合主动推理任务规划（AIP）与基于 Isaac Gym 并行采样的多模态 MPPI（M3P2I）实现反应式 TAMP。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TAMP | Task and Motion Planning | 任务与运动规划，联合求解高层符号子任务序列与底层连续避障控制 |
| MPPI | Model Predictive Path Integral | 模型预测路径积分控制，利用 Isaac Gym 多环境并行 rollout 采样评估代价并加权更新动作 |
| AIP | Active Inference Planner | 主动推理任务规划器，依据期望偏好与离散观测在线自适应选择当前动作子任务 |
| RPC | Remote Procedure Call | 远程过程调用，仓库使用 `zerorpc` 解耦后台并行 rollout 规划器与前台“真实系统”仿真器 |

## 为什么重要

在物体可能被人为移动或存在动态障碍物的桌面操作场景中，传统开环 TAMP 一旦环境改变就需耗时重规划，而单峰采样 MPPI 在“推（push）”与“拉（pull）”或绕障两侧等非凸多模态策略间容易互相抵消或陷入局部极小。`m3p2i-aip` 以 GPU 并行物理仿真代替显式解析动力学模型，通过双模态分组采样与主动推理符号决策，在点质量推拉、货架取块与动态避障抓取等任务上实现了反应式闭环切换。

## 核心机制与资料入口

从 `scripts/reactive_tamp.py`、`scripts/sim.py`、`src/m3p2i_aip/planners/motion_planner/m3p2i.py` 与 `examples/` 可见其分层设计：
1. **主动推理任务规划（`task_planner/`）**：在 `examples/example_aip_panda.py` 与 `example_aip_parallel.py` 中，通过 `AiAgent` 对离散状态模板（如 `MDPIsCubeAtReal`、`MDPIsAt`）设定偏好向量（`set_preferences`），并调用 `adapt_act_sel` 或 `par_act_sel` 根据当前符号观测输出子任务动作（如 `reach` → `pick` → `place` 或驱动吸盘/夹爪开关）。
2. **多模态 MPPI 运动规划（`M3P2I`）**：`m3p2i.py` 继承自 `mppi.MPPI`，将 `K` 条并行采样轨迹划分为前半段与后半段两个模态（例如推 vs 拉），通过 `update_infinite_beta` 自适应调整逆温度 `beta` 使有效样本数 `eta` 收敛在 `[3, 10]` 区间内，并通过 `get_pull_preference` 比较两模态总权重决定吸盘或分支倾向。
3. **双进程 ZeroRPC 协同架构**：`scripts/reactive_tamp.py` 运行包含 `cfg.mppi.num_samples` 个无头环境的 `IsaacGymWrapper` 作为规划服务端，接收来自前台的单环境状态字节流（`bytes_to_torch`），执行并行 rollout 并返回最优首步控制量；`scripts/sim.py` 作为带图形界面的客户端连接 `tcp://127.0.0.1:4242` 驱动单环境可视化“真实系统”，支持键盘实时干扰方块与动态障碍物。

### 项目流程

```mermaid
flowchart LR
    Sim["前台系统 (scripts/sim.py, 1 Env + Viewer)"] -->|ZeroRPC 发送 dof/root 状态| Server["后台规划服务端 (scripts/reactive_tamp.py)"]
    Server --> AIP["主动推理任务规划 (task_planner / AiAgent)"]
    AIP -->|当前符号子目标| Cost["Objective 运行代价函数"]
    Cost --> M3P2I["M3P2I 多模态 MPPI (m3p2i.py)"]
    M3P2I <-->|并行 rollout| Rollout["无头 IsaacGymWrapper (num_samples Envs)"]
    M3P2I -->|最优动作 & 吸盘指令| Sim
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Server as "规划服务端 (scripts/reactive_tamp.py)"
    participant Client as "可视化客户端 (scripts/sim.py)"
    participant AIP as "任务规划 (task_planner)"
    participant MPPI as "运动规划 (M3P2I / IsaacGymWrapper)"

    Server->>MPPI: "初始化 num_samples 个并行 Isaac Gym 环境并监听 ZeroRPC (4242)"
    Client->>Client: "初始化 num_envs=1 带图形界面仿真并连接 tcp://127.0.0.1:4242"
    loop "每个控制步 (支持键盘移动物体干扰)"
        Client->>Server: "调用 planner.run_tamp(_dof_state, _root_state)"
        Server->>MPPI: "同步各并行 rollout 环境的初始位姿与关节状态"
        Server->>AIP: "tamp_interface() 结合观测更新任务状态与偏好"
        Server->>MPPI: "motion_planner.command() 采样多模态轨迹并自适应更新 beta"
        MPPI-->>Client: "返回最优控制动作 bytes 并通过 get_suction() 同步吸盘状态"
        Client->>Client: "set_dof_velocity_target_tensor 并 sim.step() 步进画面"
    end
```

图依据：基于提交 `0745c7b` 下的 `scripts/reactive_tamp.py`、`scripts/sim.py`、`src/m3p2i_aip/planners/motion_planner/m3p2i.py` 与 `examples/example_aip_panda.py` 整理。

## 工程实践

- **Isaac Gym 与 Python 版本约束**：`pyproject.toml` 与 `thirdparty/README.md` 要求 Python 3.8（Conda 环境 `m3p2i-aip`）、`torch==1.13.1`、`torchvision==0.14.1`、`hydra-core` 与 `zerorpc`；核心仿真器 `IsaacGym_Preview_4_Package` 不在 PyPI 上分发，必须登录 NVIDIA Developer 官网下载后解压至 `thirdparty/` 目录并可编辑安装。
- **双终端启动方式**：除无需 `reactive_tamp` 的键盘演示 `examples/example_key.py` 或纯符号示例 `example_aip_panda.py` 外，完整 TAMP 演示需分别在两个终端启动 `python3 reactive_tamp.py -cn config_panda ...` 与 `python3 sim.py -cn config_panda ...`（Hydra 配置位于 `src/m3p2i_aip/config/`）。
- **常见图形与 NumPy 报错规避**：`thirdparty/README.md` 提醒若出现黑屏需设置 `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`；若遇 `np.float` 报错需将其替换为 `np.float32`。

## 局限

- 本页是对固定提交 `0745c7b161d946526a6401ca2dcb5f8a3b745902` 的静态源码与文档核对，未获取 Isaac Gym Preview 4 闭源安装包或运行双终端 TAMP 仿真。
- 仓库直接绑定已停止主线更新的 NVIDIA Isaac Gym Preview 4（Python 3.8 + PyTorch 1.13.1 + Vulkan 渲染），迁移至 Isaac Lab 或 MuJoCo 需重写 `IsaacGymWrapper` 仿真接口。
- 规划器与“真实系统”之间虽已通过 ZeroRPC 分离，但真机部署仍需把 `sim.py` 替换为真实机械臂状态读取与速度/吸盘控制桥接，并保障实时控制频率。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/tud-amr/m3p2i-aip)
- [核对的 README](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/README.md)
- [服务端入口 reactive_tamp.py](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/scripts/reactive_tamp.py)
- [M3P2I 核心实现 m3p2i.py](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/src/m3p2i_aip/planners/motion_planner/m3p2i.py)
- [档案与版本信息](../../sources/repos/repo-tud-amr-m3p2i-aip.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
