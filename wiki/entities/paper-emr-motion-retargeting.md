---
type: entity
project_id: emr-motion-retargeting
arxiv: "2612.03948"
project: https://rcl-robotics.github.io/emr-project/
code: https://github.com/Beat-in-our-hearts/EMR
status: complete
updated: 2026-12-25
tags: [paper, humanoid, dexterous-hand, motion-retargeting, seu, mbzuai]
summary: "用预计算几何代理和固定预算的约束筛选，在 CPU 上统一处理人形行走、灵巧手与全身人-物重定向。"
original:
  - ../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md
sources:
  - ../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md
  - ../../sources/repos/emr-v0191.md
  - ../../sources/repos/emr-v0210.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/loco-manipulation.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./rp1-description.md
---

# EMR：面向人形机器人与灵巧手的高效高保真动作重定向 | EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands

## 一句话定义

用预计算几何代理和固定预算的约束筛选，在 CPU 上统一处理人形行走、灵巧手与全身人-物重定向。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | Zuxing Lu、Jinyi Sun、Han Zhou、Changyin Sun、Xingxing Zuo；东南大学、穆罕默德·本·扎耶德人工智能大学 |
| 原文 | [arXiv 2612.03948v1](https://arxiv.org/abs/2612.03948v1) |
| 项目 | [官方项目页](https://rcl-robotics.github.io/emr-project/) |

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HOI | Human–Object Interaction | 人和物体的交互 |
| QP | Quadratic Program | 二次优化子问题 |
| FPS | Frames per Second | 这里为重定向吞吐帧率 |

## 为什么重要

单看关节位置误差不足以衡量参考轨迹，地面穿透或手物接触漂移会使后续策略难以跟踪。

## 核心机制与流程

离线为地板、机器人身体与物体预计算几何代理；逐帧构造贴合、支撑和防穿透约束，仅保留最相关的固定数量候选。用线性化的运动学约束和松弛变量求解身体与手部关节；全身 HOI 将身体运动与双手接触按共有物体对齐。灵巧手与 HOI 需要手姿输入，纯身体动捕不能直接完成手物重定向。

```mermaid
flowchart LR
    A["人类动作与机器人物体模型"] --> B["离线计算接触和碰撞代理"]
    B["离线计算接触和碰撞代理"] --> C["在线筛选并线性化活跃约束"]
    C["在线筛选并线性化活跃约束"] --> D["迭代求解机器人运动学"]
    D["迭代求解机器人运动学"] --> E["导出轨迹和接触指标"]
```

## v0.2.10：最新官方版本（2026-12-23）

[固定提交](https://github.com/Beat-in-our-hearts/EMR/tree/0fe882a498618c096c76ed56aa8296e94be064af) 的 README、CHANGELOG、ASSETS、TELEOP 和配置／核心源码已复核。原论文 v1 仍是 66 页，以下为后续软件更新，不能并入论文原始实验结果。

| 版本 | 重要变化与边界 |
|---|---|
| v0.2.1 | RP Hand 的多项式耦合加入流式求解器，支持单手和双手；旧 v0.1.x 离线限制已解除。 |
| v0.2.3–0.2.8 | G1/RP1 parkour 直接全局轨迹求解与局部 polish，分片/断点续跑、50Hz SuperVisualMimic 导出、HumanML3D Y-up 到 Z-up 转换；速度为作者报告的版本对照。 |
| v0.2.6 | Anchor 1 50Hz 五点 ZMQ v5、L1/L2/L3标定、G1+Revo2异步手线程、CPU MuJoCo Sim-Deploy（200Hz物理）；作者 LAFAN1 8段无摔倒，约0.3ms EMR 与5.0ms ONNX，不是硬件通信延迟。 |
| v0.2.9 | 实验性 MANO 手物去穿透，整段51参数求解（作者266–679 FPS单核）；手物网格布尔交集体积是几何指标，不是接触力。 |
| v0.2.10 | BrainCo Revo3 21独立DoF 离线及单手/双手流式重定向；非零/非法 locomotion local_offset 现在被拒绝，避免误以为追踪连杆偏置点。 |

Revo3 拇指5关节、其余四指各4关节，导入厂商 URDF 和实际碰撞、触觉几何；输入21关键点或 MANO，并不意味着触觉闭环或使用 RevoHuman 数据训练。Anchor 1 Sim-Deploy 没有 Unitree SDK2/CycloneDDS 或手部串口/CAN，Revo2 权重/接口不能推断为 Revo3 真机支持。

实际本地 AST 10 文件、核对21关节注册与 RP Hand/Revo3 流式列表；CPU 原子NPZ写读、缺字段及损坏识别三项通过。未执行 JAX 求解器、真机或完整仿真。详见[新版源码核对归档](../../sources/repos/emr-v0210.md)。

## v0.1.9.1：RP1 与 RP Hand 的历史支持范围

以下按 [官方发布与变更记录](https://github.com/Beat-in-our-hearts/EMR/blob/2c987d378629b8e8b468e947ad3af513d7ff2ee9/CHANGELOG.md) 核对，是软件支持矩阵，不是论文实验矩阵。

| 任务 | RP1 / RP Hand |
|---|---|
| 人形离线 Locomotion | RP1 28 DoF，SOMA 或 SMPL-X 输入；按适配选择 LAFAN1、100STYLE、BONES-SEED、CalTennis 等数据，不代表任意数据集和人体模型均可组合。 |
| 灵巧手离线 Dexterous | RP Hand（DH116S：6 主动 + 5 耦合），MANO 单手或双手，可考虑物体接触与穿透；公开工具包含 GRAB、ARCTIC、OakInk2 等适配。 |
| 全身离线 HOI | RP1 + RP Hand 是五种组合之一；另四种是 G1 或 H2 分别配 SHARPA Wave 或 Dex5-1。RP1 组合在 v0.1.9 更新了 `hand_first`、`hand_first_fast`、`two_stage` 的腕部与耦合关节处理；HUMOTO 属于这条全身和物体任务链。 |
| 在线 Teleop | RP1 **身体**支持全身、五点和四点流式重定向；**RP Hand 在 0.1.x 仅支持离线，不支持手部流式遥操。** |

v0.1.5 加入 RP1、RP Hand 和组合；v0.1.9.1 新增离线行走导出前的 `--smooth-output`，默认关闭。作者以 30 Hz 的 SOMA LAFAN1 样本报告 RP1 的关节 jerk RMS 从 417 降至 246；同一跨本体评测中足滑有小幅增加，后处理耗时单列，不是实时控制收益或真机稳定性证明。

## 源码运行时序图

以固定提交的 `scripts/retarget/locomotion.py` 为例。Dexterous、HOI 和因果流式 Teleop 走各自入口，不会调用此离线导出平滑。平滑默认使用 9 帧窗口，若会违反配置中的碰撞或速度保护，则保留相应已求解姿势。

```mermaid
sequenceDiagram
    participant I as locomotion CLI
    participant R as LocomotionRetargeter
    participant S as CPU 运动学求解
    participant O as 输出文件
    I->>R: 单一人体模型、运动片段、RP1 配置
    R->>S: retarget_many 批量求解
    S-->>R: 未平滑的轨迹
    opt 显式 smooth-output
        I->>R: smooth 后处理与安全检查
    end
    I->>O: 保存 NPZ 和 summary.json
    Note over O: 求解用时与后处理用时分开
```

## 实验与评测

作者在六个数据集、G1/H2 和两种灵巧手上报告，单 CPU 线程较接触感知基线快 8–600 倍；论文表4/5主表默认启用 capsule 自碰撞约束及地面支撑点；无自碰撞属于单独速度/消融设置。复现须对齐开关。G1 LAFAN1 SOMA 1,823 FPS、Foot@2=0%（GMR BVH 703 FPS、8.98%，输入不同）；脚底穿透阈值2mm并非动力学稳定性。12行中11行 Self@10=0%，H2 100STYLE SMPL-X <0.01%。SHARPA/Dex5-1 灵巧手 HM 68–373 FPS、KP 448–1,342 FPS；四个全身HOI配置 32条GRAB 回放的 C@5/P2=41.4–48.7%、120–141 FPS。下游闭环学习验证针对全身行走，不是灵巧抓取或全身 HOI 的真机成功率。

## 方法对比

EMR 在接触精度与速度上与接触感知基线比较。OmniRetarget 的交互网格与数据增广是另一条几何重定向路线，两者不能只以单项 FPS 排序。

## 工程实践

固定输入轨迹、机器人资产版本、CPU 线程数和自碰撞开关；分别量化接触、穿透及耗时，再用仿真确认策略训练可行。

## 局限与工程提示

纯运动学不约束平衡、摩擦锥或电机力矩；薄壁、快速动作仍可能出现短时穿透。不同机型的发布支持不等于论文验证了全部任务。EMR 核心代码为 Apache-2.0，但作者标注 RP1 和 RP Hand 上游资产没有指定许可证，不能用算法许可证替代资产授权。

## 结论

几何代理加约束筛选适合大批量生成参考动作；动态可执行性要在下游闭环评测中验证。

- 复现原论文以 v1 原始设置和输入模态为准；新版本流水线不等于论文新增真机结果。
- 若需要最新手部支持，RP Hand 流式使用0.2.1以后，Revo3使用0.2.10；先核对关节、模型版本和许可。
- 离线穿透、接触、脚滑、真实任务成功与时间成本分别评估；数据/资产未明确许可者不再分发。

## 关联页面

- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [移动操作](../tasks/loco-manipulation.md)
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)
- [RP1 本体描述仓](./rp1-description.md)：区分厂商原始资产、EMR 派生模型与实际部署。

## 参考来源

- [v0.2.10 最新源码核对](../../sources/repos/emr-v0210.md)
- [v0.1.9.1 源码、资产与验证归档](../../sources/repos/emr-v0191.md)
- [原文与官方资源归档](../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md)

## 推荐继续阅读

- [EMR 官方复现实验文档](https://github.com/Beat-in-our-hearts/EMR/tree/abb42e0dd692c166a2f455b3311d9ca1bd186269/docs/benchmarks)
