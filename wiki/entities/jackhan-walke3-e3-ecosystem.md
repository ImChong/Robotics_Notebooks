---
type: entity
title: JackHan-Sdu WalkE3 / HumanoidE3 工具链生态
tags: [humanoid, mujoco, locomotion, deployment, onnx, lcm, dataset, jackhan-sdu]
summary: "围绕 Yobotics 系 Walker 泰山 / HumanoidE3（21-DoF）的一组开源仓：运动数据处理、MuJoCo 手柄仿真、RL 控制器与 ONNX/TorchScript 部署，以及 FEAP 论文配套与视觉深度变体。"
updated: 2026-11-13
status: complete
related:
  - ./jackhan-mujoco-walke3-simulation.md
  - ./jackhan-walke3-dataset.md
  - ./jackhan-walke3-controller.md
  - ./jackhan-yobotics-e3-algorithm-template.md
  - ./jackhan-feap-mujoco-deployment.md
  - ./jackhan-feapvision-mujoco-deployment.md
  - ./mujoco.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/jackhan-mujoco-walke3-simulation.md
  - ../../sources/repos/jackhan-walke3-dataset.md
  - ../../sources/repos/jackhan-walke3-controller.md
  - ../../sources/repos/jackhan-algorithm-template-for-developer.md
  - ../../sources/repos/jackhan-feap-mujoco-deployment.md
  - ../../sources/repos/jackhan-feapvision-mujoco-deployment.md
original: ../../sources/repos/jackhan-mujoco-walke3-simulation.md
---

# JackHan-Sdu WalkE3 / HumanoidE3 工具链生态

## 一句话定义

将 JackHan-Sdu 维护的 WalkE3 数据、MuJoCo 手柄仿真、WalkE3 控制器、LCM 算法模板与两条 FEAP 部署仓组织成一条可读的人形工程工具链。

**本页**把同一作者维护的六条 GitHub 线串成「数据 → 仿真/训练侧载 → 控制栈 → 外接算法 → 论文级部署」的阅读地图；各子页只展开单仓职责与数据流。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| ONNX | Open Neural Network Exchange | 跨框架神经网络模型交换格式 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |

## 为什么重要？

- **同一机器人形态（E3 / 21-DoF）** 在多个仓里复用 MJCF、策略形态（PyTorch / ONNX / TorchScript）与输入设备（手柄/键盘），适合对照「演示仿真」「数据管线」「真机控制栈」「研究论文部署」四类工程目标。
- **与 Locomotion / Sim2Real 主线对齐**：从 CSV 运动档案到 MuJoCo 回放，再到 ONNX 推理与状态机模式切换，覆盖了常见的人形落地切片。

## 流程总览（六仓关系）

```mermaid
flowchart LR
  subgraph data["运动数据"]
    DS[WalkE3-Dataset<br/>CSV→JSON 运动]
  end
  subgraph simdemo["仿真演示"]
    SIM[Mujoco-WalkerE3-Simulation<br/>PyTorch 策略 + 手柄]
  end
  subgraph stack["控制与扩展"]
    CTRL[WalkE3-Controller<br/>仿真/硬件 + ONNX + FSM]
    ALG[Algorithm_Template<br/>LCM 外接算法]
  end
  subgraph feap["FEAP 部署线"]
    FONNX[Feap_Mujoco_deployment<br/>Encoder+Actor ONNX]
    FVIS[FeapVision_Mujoco_deployment<br/>深度 + TorchScript]
  end

  DS -->|"轨迹/先验参考"| SIM
  DS -->|"可接训练或对比"| FONNX
  DS -->|"可接训练或对比"| FVIS
  SIM -->|"同形态策略迁移思路"| CTRL
  CTRL -->|"DEVELOPMENT 模式"| ALG
  FONNX -.->|"多风格地形策略"| CTRL
  FVIS -.->|"视觉策略形态"| CTRL
```

## 各子页入口

| 子页 | 解决的问题 |
|------|------------|
| [Mujoco WalkerE3 手柄仿真](./jackhan-mujoco-walke3-simulation.md) | 开箱即玩：预置 `.pt` 策略 + `e3.yaml` + 手柄速度指令 |
| [WalkE3 数据集工具](./jackhan-walke3-dataset.md) | CSV 运动列格式、体坐标速度、MuJoCo JSON 回放 |
| [WalkE3 控制器框架](./jackhan-walke3-controller.md) | 双进程仿真/控制、ONNX、FSM 模式与安全层 |
| [Yobotics E3 算法模板](./jackhan-yobotics-e3-algorithm-template.md) | `AlgorithmBase` + LCM 的 50Hz/500Hz 外环模板 |
| [FEAP MuJoCo 部署](./jackhan-feap-mujoco-deployment.md) | FEAP 论文 ONNX 双网在 E3 场景的交互验证 |
| [FEAP Vision 部署](./jackhan-feapvision-mujoco-deployment.md) | 深度图 + 本体观测 + TorchScript |

## 源码运行时序图

生态中可直接开箱运行的 MuJoCo 手柄仿真入口位于 `JackHan-Sdu/Mujoco-WalkerE3-Simulation`（`main` 分支）。`deploy_mujoco_gamepad.py` 加载 `configs/e3.yaml`、MJCF 场景与 TorchScript 策略，在被动 Viewer 主循环内按 50Hz 采样手柄指令并按 `control_decimation` 降采样推理、以高频 PD 力矩驱动仿真步进。

```mermaid
sequenceDiagram
  autonumber
  actor User as 操作者
  participant Main as deploy_mujoco_gamepad.py
  participant Cfg as configs/e3.yaml
  participant GP as utils/gamepad_utils.py
  participant Dist as utils/disturbance_utils.py
  participant Math as utils/math_utils.py
  participant MJ as MuJoCo MjModel 与 MjData
  participant Policy as TorchScript 策略

  User->>Main: 启动 python deploy_mujoco_gamepad.py e3.yaml
  Main->>Cfg: 读取 xml_path / policy_path / kps / kds / dt
  Main->>MJ: MjModel.from_xml_path + MjData 初始化
  Main->>Policy: torch.jit.load 加载 policy_path
  Main->>GP: init_gamepad 初始化手柄映射
  Main->>Dist: set_disturbance_body_id 绑定扰动刚体
  Main->>MJ: mujoco.viewer.launch_passive 启动视图

  loop viewer.is_running 且未超时
    opt 满 0.02s 手柄采样周期
      User->>GP: 摇杆速度与按键模式输入
      GP->>Main: update_cmd_from_gamepad 返回 cmd
    end
    Main->>Dist: apply_disturbance_force 施加外力扰动
    Main->>Math: pd_control 计算关节力矩 tau
    Main->>MJ: 写入 d.ctrl 并执行 mj_step
    opt counter 整除 control_decimation
      MJ-->>Main: 读取 qpos qvel quat omega
      Main->>Math: get_gravity_orientation 拼接 obs
      Main->>Policy: policy 前向推理输出 action
      Main->>Main: 更新 target_dof_pos 并可选触发 plot_data
    end
    Main->>MJ: viewer.sync 刷新视图与相机跟踪
  end
```

## 工程实践

- **最短复现路径：** 手柄若非默认 Logitech / Betop 映射先运行 `python calibrate_gamepad.py`，随后执行 `python deploy_mujoco_gamepad.py e3.yaml`。
- **已核查仓库文件（`JackHan-Sdu/Mujoco-WalkerE3-Simulation` @ `main`）：** `README.md`、`deploy_mujoco_gamepad.py`、`configs/e3.yaml`、`calibrate_gamepad.py`、`utils/gamepad_utils.py`、`utils/disturbance_utils.py`、`utils/math_utils.py`、`utils/mode_utils.py`、`utils/plot_utils.py`、`utils/viewer_utils.py`。

## 常见误区或局限

- **2026-11-13 维护复核：** 已核对六仓官方 README：数据工具、控制器、算法模板与两条 FEAP 部署线仍分别承担本页所列职责，具体固定版本见各子页的复核记录；[手柄仿真 README（5439e1e）](https://github.com/JackHan-Sdu/Mujoco-WalkerE3-Simulation/blob/5439e1ec4999d47b5c1b120181a1c2de088c079f/README.md) 仍以 `.pt` 策略和 `deploy_mujoco_gamepad.py e3.yaml` 为入口，并披露台阶首步穿透及长时间站立打滑。此处是接口与职责复核，未验证六仓组合运行。
- **许可证与商用**：各仓许可以仓库根目录为准；本知识页不构成使用授权建议。
- **环境假设**：控制器 README 写明 **Ubuntu 20.04**；FEAP / 视觉部署 README 强调 **Linux + Conda** 与特定 Python 版本，跨版本需自行验证依赖。
- **「同一作者」≠「单一产品」**：WalkE3 与 FEAP 论文线在目标读者上不同，合并选型时仍以你的论文/硬件约束为准。

## 与其他页面的关系

- **[MuJoCo](./mujoco.md)**：上述仓的物理与渲染底座。
- **[Locomotion](../tasks/locomotion.md)**：任务层视角，对照速度指令、地形与稳定性指标。
- **[Sim2Real](../concepts/sim2real.md)**：控制器仓显式支持仿真/硬件双模式，是典型 Sim2Real 工程切片的参考栈。

## 参考来源

- [Mujoco-WalkerE3-Simulation 仓库归档](../../sources/repos/jackhan-mujoco-walke3-simulation.md)
- [WalkE3-Dataset 仓库归档](../../sources/repos/jackhan-walke3-dataset.md)
- [WalkE3-Controller 仓库归档](../../sources/repos/jackhan-walke3-controller.md)
- [Algorithm_Template_For_Developer 仓库归档](../../sources/repos/jackhan-algorithm-template-for-developer.md)
- [Feap_Mujoco_deployment 仓库归档](../../sources/repos/jackhan-feap-mujoco-deployment.md)
- [FeapVision_Mujoco_deployment 仓库归档](../../sources/repos/jackhan-feapvision-mujoco-deployment.md)

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，理解策略训练的优化目标。
- [Mujoco WalkerE3 手柄仿真](./jackhan-mujoco-walke3-simulation.md)
- [WalkE3 数据集工具](./jackhan-walke3-dataset.md)
- [WalkE3 控制器框架](./jackhan-walke3-controller.md)
- [Yobotics E3 算法模板](./jackhan-yobotics-e3-algorithm-template.md)
- [FEAP MuJoCo 部署](./jackhan-feap-mujoco-deployment.md)
- [FEAP Vision MuJoCo 部署](./jackhan-feapvision-mujoco-deployment.md)

## 推荐继续阅读

- GitHub 组织入口：<https://github.com/JackHan-Sdu?tab=repositories>（以作者最新说明为准）
