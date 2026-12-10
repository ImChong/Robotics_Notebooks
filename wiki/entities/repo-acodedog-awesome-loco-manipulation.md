---
type: entity
status: complete
project_id: repo-acodedog-awesome-loco-manipulation
updated: '2026-12-10'
tags:
- repo
- github
summary: aCodeDog/awesome-loco-manipulation 的独立仓库级详情；面向移动操作（Loco-Manipulation）的文献脉络索引与多平台 URDF/USD 机器人模型集合。
code: https://github.com/aCodeDog/awesome-loco-manipulation
repository_owner: aCodeDog
original:
- ../../sources/repos/repo-acodedog-awesome-loco-manipulation.md
sources:
- ../../sources/repos/repo-acodedog-awesome-loco-manipulation.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# awesome-loco-manipulation 仓库详情 | aCodeDog/awesome-loco-manipulation

## 一句话定义

`aCodeDog/awesome-loco-manipulation` 是一个面向足式、轮腿式与移动操作（Loco-Manipulation）研究的策展型文献索引与机器人模型资产仓库，将控制优化、强化学习控制与具身基础模型按方法学与构型系统归类，并随仓分发多款带臂机器人模型。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| README | Read Me | 维护者给出的仓库用途、分类目录与资产索引说明 |
| MPC | Model Predictive Control | 模型预测控制，仓库第一大类全身控制与多接触规划的核心方法 |
| RL | Reinforcement Learning | 强化学习，仓库第二大类全身运动与操作策略训练方法 |
| BFM | Behavioral Foundation Model | 行为基础模型，面向零样本全身控制的行为表征与策略底座 |
| VLA | Vision-Language-Action | 视觉-语言-动作模型，直接连接多模态感知与机器人动作输出 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，仓库 `robots/` 目录提供的运动学与动力学模型文件 |

## 为什么重要

移动操作同时跨越移动平衡（Locomotion）与末端交互（Manipulation）两个子领域，论文与开源模型长期分散在模型优化、全身 RL 与具身大模型社区中。该仓库通过方法学三级主线、构型标签与研究组谱系表，提供跨方向检索入口，并直接汇总了带碰撞体与惯量参数的四足带臂及移动机械臂 URDF/USD 资产，降低仿真建模的起步成本。

## 核心机制与资料入口

仓库结构分为 `readme.MD` 知识目录与 `robots/` 模型资产两大部分：

1. **三阶段方法学文献索引（`readme.MD`）**：先以人形移动操作综述（`arXiv:2501.02116`）与行为基础模型综述（`arXiv:2506.20487`）定锚，再展开三大板块：
   - **基于模型的控制与规划**：覆盖全身 MPC、多接触规划与控制、接触隐式轨迹优化（Contact-Implicit TO）、重物分层优化、力/阻抗交互控制、ZMP/DCM 步态生成以及轮腿/四足带臂专项。
   - **基于学习的控制**：涵盖全身 RL 控制、人类动作跟踪与重定向（Motion Tracking & Retargeting）、视觉感知移动操作、技能混合（Skill Blending）、遥操作数据采集与扩散策略。
   - **基础模型与高层推理**：覆盖 BFM、VLA、VLM/LLM 高层规划器以及世界模型/世界-动作模型（WAM）。
2. **研究团队谱系与机器人模型表**：`readme.MD` 汇总了 NVIDIA GEAR、CMU LeCAR、UCSD、Stanford、ETH Zurich RSL/CRL 等团队的技术演进脉络；`robots/` 目录包含 `Go2-Arx`（`robots/go2_arx`）、`B1-Z1`（`robots/B1_Z1`）、`Aliengo-Z1`（`robots/aliengoZ1`）、`PR2`（`robots/mobile_manipulator/pr2`）、`Ridgeback-UR5`（`robots/mobile_manipulator/ridgeback_ur5`）与 `Mabi-Mobile`（`robots/mobile_manipulator/mabi_mobile`）的 URDF、USD 与碰撞/视觉网格文件。

### 项目组织流程

```mermaid
flowchart LR
    A["综述锚点 (2501.02116 / 2506.20487)"] --> B["方法学三大分支"]
    B --> C["模型控制与优化 (MPC / TO)"]
    B --> D["学习控制与遥操作 (RL / Diffusion)"]
    B --> E["基础模型与推理 (BFM / VLA / WAM)"]
    F["构型与研究组谱系"] --> B
    G["机器人模型资产 (robots/ URDF & USD)"] --> H["仿真器导入 (Gazebo / Isaac / RViz)"]
```

## 源码运行时序图

**不适用**：本仓库主体为 Loco-Manipulation 论文文献清单（`readme.MD`）与多款机器人 URDF/USD/Mesh 模型资产（`robots/`），仅在 `robots/aliengoZ1/meshes/z1_description/` 子目录附带基础的 `z1_rviz.launch` 可视化配置，不含独立可执行的控制算法、训练管线或 CLI 程序入口。

## 工程实践

- 引用或导入 `robots/` 中的 URDF 与 `.usd` 文件时，需逐一核对表格中各子目录对应的开源许可（如 Go2-Arx、B1-Z1、Aliengo-Z1、PR2 为 BSD-3-Clause，Ridgeback-UR5 为 Apache 2.0，Mabi-Mobile 未标注许可；`Airbot` 指向外部仓库链接）。
- 若用于仿真器物理加载，使用前应在目标仿真引擎中复核惯量矩阵、关节限位与碰撞几何网格路径，因为本仓库自身未提供物理一致性测试脚本。

## 局限

本页基于提交 `ffb08c2b8a98` 的静态文档与目录树核对，未下载并加载其中的 URDF/USD 模型到仿真器中进行运动学或动力学验证，也未逐条访问外部论文与代码仓库链接，更不构成对第三方模型网格版权与商用许可的法律合规审计。仓库根级未设置统一 `LICENSE` 文件。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/aCodeDog/awesome-loco-manipulation)
- [核对的 README](https://github.com/aCodeDog/awesome-loco-manipulation/blob/ffb08c2b8a981f8c82147a00a5294ca75c5da611/readme.MD)
- [Unitree B1+Z1 模型定义](https://github.com/aCodeDog/awesome-loco-manipulation/blob/ffb08c2b8a981f8c82147a00a5294ca75c5da611/robots/B1_Z1/urdf/b1.urdf)
- [Go2+Arx 模型定义](https://github.com/aCodeDog/awesome-loco-manipulation/blob/ffb08c2b8a981f8c82147a00a5294ca75c5da611/robots/go2_arx/urdf/go2_arx.urdf)
- [档案与版本信息](../../sources/repos/repo-acodedog-awesome-loco-manipulation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
