---
type: method
tags: [perception, control, visual-servoing, manipulation, camera]
status: complete
updated: 2026-12-10
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../concepts/tactile-sensing.md
  - ../tasks/manipulation.md
  - ../concepts/state-estimation.md
  - ../formalizations/behavior-cloning-loss.md
  - ../entities/paper-tacrefinenet-tactile-grasp-refinement.md
  - ../entities/paper-robotic-servo-dynamic-imitation.md
  - ../entities/paper-optisight-embodied-navigation.md
sources:
  - ../../sources/papers/perception.md
  - ../../sources/papers/tacrefinenet_arxiv_2509_25746.md
  - ../../sources/papers/robotic_servo_tracking_arxiv_2609_14589.md
  - ../../sources/papers/optisight_arxiv_2608_23354.md
original:
  - ../../sources/papers/perception.md
  - ../../sources/papers/tacrefinenet_arxiv_2509_25746.md
summary: "视觉伺服（Visual Servoing）将相机图像特征的误差直接反馈到机器人运动控制器中，形成闭环视觉控制，有效克服了传统“查表式”抓取的开环误差。"
---

# Visual Servoing（视觉伺服控制）

**视觉伺服 (Visual Servoing)** 是一门将计算机视觉（Computer Vision）与经典控制理论（Control Theory）深度融合的技术。它不依赖于将图像构建为复杂的 3D 静态世界模型，而是直接**利用相机画面中的图像特征（Image Features）计算误差，并将其作为反馈信号实时计算机器人的运动指令**。

这使得机器人在面对目标物体移动、环境扰动以及自身运动学标定不准确时，仍然能够精准地完成追踪、抓取或对齐任务。

## 一句话定义

**视觉伺服 (Visual Servoing)** 直接根据实时图像特征误差或视觉相对位姿误差高频反馈计算机器人速度/位姿增量，实现抗扰动、低依赖三维重建的闭环视觉控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

在抓取或对准末端时，纯开环“先估计 3D 位姿再盲走轨迹”极易受目标移动与手眼标定误差影响；30–60 Hz 闭环视觉伺服既可作为精细对齐底层，也常与 VLA / VLM 组成混合控制架构。

## 核心原理与技术路线

在传统的“抓取流水线（Grasp Pipeline）”中，相机拍照并估计 3D 坐标后规划轨迹盲走，目标一旦移动 1 cm 便会抓空；**视觉伺服**将控制拆成在 2D 像素空间计算误差的 IBVS 与在 SE(3) 空间计算误差的 PBVS，形成 30Hz–60Hz 闭环。

### 核心理念：闭环视觉

在传统的“抓取流水线（Grasp Pipeline）”中：
1. 相机拍照 -> 2. 位姿估计算法算出物体 3D 坐标 -> 3. 规划一条末端到坐标的轨迹 -> 4. 盲摸（开环执行）。
如果在步骤 4 的过程中物体移动了 1 厘米，机器人就会抓空。

**视觉伺服**打破了这种开环模式，将其变为一个高频闭环（通常 30Hz-60Hz）：
在每一步，控制器都在计算“当前画面中目标的位置”与“期望画面中目标的位置”的误差，并计算出让机械臂向期望位置靠近的即时速度指令。

## 主要技术路线

根据误差是在 2D 图像平面计算，还是在 3D 三维空间计算，视觉伺服分为两类：

```mermaid
flowchart LR
  C["实时相机图像特征 s (角点/边缘/触觉图)"] --> T{"误差计算空间"}
  T -->|"IBVS (2D 像素空间)"| IB["像素误差 s - s*<br/>经图像雅可比伪逆 L_s+ 求速度 v_c"]
  T -->|"PBVS (3D 位姿空间)"| PB["估计相对位姿 c_T_o<br/>在 SE(3) 中求位姿误差并控末端"]
  IB & PB --> R["高频闭环 (30-60 Hz) 驱动机械臂消除视觉误差"]
  R --> C
```

### 1. 基于图像的视觉伺服 (Image-Based Visual Servoing, IBVS)
- **原理**：直接在 2D 图像平面上计算特征点（如角点、边缘、孔洞中心）的像素坐标 $(u, v)$ 与期望像素坐标 $(u^*, v^*)$ 的误差。
- **数学核心**：需要计算**图像雅可比矩阵 (Image Jacobian / Interaction Matrix)** $\mathbf{L_s}$，它描述了相机的 3D 空间速度 $\mathbf{v_c}$ 如何引起图像特征点像素速度 $\mathbf{\dot{s}}$ 的变化：$\mathbf{\dot{s}} = \mathbf{L_s} \mathbf{v_c}$。控制律通常基于求伪逆来反推相机速度：$\mathbf{v_c} = -\lambda \mathbf{L_s}^+ (\mathbf{s} - \mathbf{s}^*)$。
- **优点**：极度鲁棒。不需要知道物体的精确 3D 模型，对相机的内参（焦距等）标定误差具有极强的抵抗力。
- **缺点**：容易遇到局部极小值；机器人末端可能在 3D 空间中走出极其奇怪的弧线轨迹（因为它是严格按照图像 2D 直线走），甚至可能导致手眼相机退退（Camera Retreat）问题。

### 2. 基于位置的视觉伺服 (Position-Based Visual Servoing, PBVS)
- **原理**：先从 2D 图像中提取特征，利用相机的内外参，实时估算出目标物体相对于相机的 3D 相对位姿 $({}^c\mathbf{T}_o)$，然后在 3D 三维空间（SE(3)）中计算当前位姿与期望位姿的误差，并生成运动指令。
- **优点**：末端执行器在 3D 空间中的运动轨迹是最优的（如走直线），不会发生退退问题。
- **缺点**：强烈依赖精准的相机标定（Camera Calibration）和完美的 3D CAD 模型估计算法。一旦标定出现少许偏差，控制立刻发散。

## 工程实践与学习范式地位

### 在现代机器人学习中的地位

尽管端到端的视觉强化学习（Vision-based RL）和基础模型（VLA）正在崛起，但传统视觉伺服的思想依然是其底层地基：

1. **混合架构 (Hybrid Architecture)**：很多前沿方案使用 VLA 输出高层的抓取策略（如“抓取杯子把手”），而在最后几厘米的接触阶段，切换为经典的 IBVS 以保证极其精准的亚毫米级对齐。
2. **密集监督 (Dense Supervision)**：视觉伺服的算法（已知图像雅可比）可以直接作为模仿学习（Imitation Learning）的自动数据采集器，廉价生成海量精准的专家演示轨迹。
3. **触觉对偶 (Tactile Servoing)**：当指尖遮挡或边缘几何让视觉失效时，可用当前/目标触觉图代替图像特征——[TacRefineNet](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) 即把 IBVS 式「特征误差 → 增量运动」落到多指压阻触觉上。
4. **轨迹级动态约束**：对移动目标，单靠即时特征误差可能产生迟滞或振荡；[Robotic Servo Tracking with Dynamic Imitation Constraints](../entities/paper-robotic-servo-dynamic-imitation.md) 在线变形示教轨迹并自适应选择跟踪点，把路径先验纳入闭环。
5. **语义推理 + 几何伺服导航**：[OptiSight](../entities/paper-optisight-embodied-navigation.md) 只在关键决策点调用 VLM 解释目标，连续移动交给 Grounded-SAM 定位 + 相机投影几何的确定性视觉伺服，避免让大模型持续承担低层运动控制（AI Habitat 仿真验证）。

## 局限与风险

- **IBVS 路径奇异：** 像素平面走直线时 3D 末端可能走大弧线甚至触发相机退退（Camera Retreat），且特征遮挡或丢跟踪会直接中断闭环。
- **PBVS 标定敏感：** 强依赖内外参与目标 3D 几何模型，深度噪声或标定偏置直接放大为控制稳态误差。

## 关联页面
- [AprilTag（视觉 fiducial 库）](../entities/april-tag.md) — PBVS 与标定中常用的 6D 位姿观测源
- [Tactile Sensing (触觉感知)](../concepts/tactile-sensing.md)
- [TacRefineNet（论文实体）](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) — 触觉伺服抓取精修
- [动态模仿约束移动目标跟踪（论文实体）](../entities/paper-robotic-servo-dynamic-imitation.md) — 示教轨迹级视觉伺服
- [OptiSight（论文实体）](../entities/paper-optisight-embodied-navigation.md) — VLM 语义推理 + 视觉伺服的具身导航
- [Manipulation 任务](../tasks/manipulation.md)
- [State Estimation](../concepts/state-estimation.md)
- [Behavior Cloning Loss](../formalizations/behavior-cloning-loss.md)

## 参考来源
- Chaumette, F., & Hutchinson, S. (2006). *Visual servo control. I. Basic approaches*. IEEE Robotics & Automation Magazine.
- [sources/papers/perception.md](../../sources/papers/perception.md)
- [sources/papers/tacrefinenet_arxiv_2509_25746.md](../../sources/papers/tacrefinenet_arxiv_2509_25746.md) — TacRefineNet 触觉伺服对偶案例
- [sources/papers/optisight_arxiv_2608_23354.md](../../sources/papers/optisight_arxiv_2608_23354.md) — OptiSight 语义推理与几何伺服分工

## 推荐继续阅读

- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [TacRefineNet（触觉伺服抓取精修）](../entities/paper-tacrefinenet-tactile-grasp-refinement.md)
