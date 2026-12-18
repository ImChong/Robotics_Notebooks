---
type: entity
project_id: robomirage
project: https://www.robosci.com/robomirage/
status: complete
updated: 2026-12-18
tags: [simulation, physics-engine, contact, deformable-objects, sim2real]
summary: "RoboScience 的通用物理引擎，用统一求解器处理刚体、软体与关节系统的接触；官方 xArm 7 开环抓取基准披露硬质 PLA 与柔性 TPU 指尖的仿真-真机匹配率。"
original: ../../sources/sites/roboscience-robomirage-2026.md
sources:
  - ../../sources/sites/roboscience-robomirage-2026.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/engineering-simulation-workflow.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../concepts/sim2real.md
  - ../concepts/tactile-sensing.md
  - ./newton-physics.md
  - ./tactilesim-newton.md
  - ./paper-supermimic.md
  - ./roboscience-vloa.md
---

# RoboMirage：刚柔体统一接触仿真 / RoboMirage: Unified Rigid–Deformable Contact Simulation

## 一句话定义

RoboMirage 是 RoboScience 的通用物理引擎。它在一次耦合求解中计算关节机构、刚体和可变形材料的接触响应。2026 年 12 月的新一代发布延续的是同一引擎，不是新项目或 VLOA 策略本身。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SRMR | Sim-Real Matching Rate | 配对试验中仿真与真机结果一致的比例，包含共同失败 |
| PLA | Polylactic Acid | 基准中按刚体处理的硬质指尖材料 |
| TPU | Thermoplastic Polyurethane | 基准中受力会变形的柔性指尖材料 |
| VBD | Vertex Block Descent | 对照用的 Newton 求解器之一 |
| RSI | Recursive Self-Improvement | 发布稿提出的应用方向，不是本次测到的学习结果 |

## 为什么重要

柔性指腹挤压杯柄时，形变会改变接触区域和力的方向；力的变化反过来又影响形变和物体运动。仅检查最后有没有穿模，无法回答仿真是否能重现真机的滑脱、抓住或触觉反馈。RoboMirage 公开的抓取基准提供了一个可分解的验证范式：同一命令分别在真机与多个仿真器执行，逐项统计漏判和误判。

## 核心原理

官方将新版描述为基于连续介质力学的统一求解器。它同时更新材料形变、物体动力学与多关节机构状态，并可把接触力、指尖压力等结果交给闭环控制策略。以下是公开描述的概念流程，不代表引擎 API 或可执行源码。

```mermaid
flowchart LR
  A["几何、材料和机器人关节状态"] --> C["刚体、软体与关节系统统一求解"]
  B["本步关节或腱绳指令"] --> C
  C --> D["更新接触力、变形和物体运动"]
  D --> E["输出新状态与模拟触觉"]
  E --> F["闭环策略决定下一步"]
  F --> B
```

## 评测：开环抓取不是策略成功率

官方给 xArm 7 装上 3D 打印 UMI 指尖。每个试验固定物体位姿、夹取深度和抬升高度，在仿真重放相同开环命令。唯一结果标签是抬起并保持后是否还抓住物体。根据第 2、4 节表格，可还原 RoboMirage 的配对计数：

| 材料 | 试验 | 两边均抓住 | 两边均未抓住 | 漏判 | 误判 | SRMR |
|---|---:|---:|---:|---:|---:|---:|
| 硬质 PLA | 458 | 91 | 348 | 5 | 14 | 439/458 = 95.9% |
| 柔性 TPU | 410 | 175 | 190 | 17 | 28 | 365/410 = 89.0% |

把真机全判为失败也能在柔性组拿到 218/410 = 53.2% 匹配率，这正是该报告中 PhysX 的结果；硬质组里某种杯子的 94 次试验全部真机失败，所有参试引擎都判对。因而应同时观察两种错判和按物体、夹取深度分层的结果。两组试验配置和对照不相同，不能把两个百分比当成换材料的单因素差值。

## 工程实践

- **测精度和测吞吐要分开。** 在同一 RTX PRO 6000、每步推进 10 ms 的测试里，RoboMirage 单环境柔性为 106.7 FPS、刚性为 328.5 FPS；1,024 环境总吞吐分别为 3,220 和 13,200 FPS。刚性组同规模 MuJoCo Warp 为 93,900 FPS，不能泛称 RoboMirage 最快。总吞吐也不是单环境控制频率或端到端训练速度。
- **区分真机基准与任务演示。** xArm 7 配对抓取含真机试验；Sharpa 灵巧手拧具有三维螺纹的瓶盖、Unitree G1 跑酷和把软垫压进纸箱在新版发布中是仿真训练或演示。SuperMimic 和 PHP 在不同物理引擎之间的对比是 Sim2Sim，不是证实真机上同样成功。
- **复用评测思路，不照搬百分比。** 新夹爪/新工位应固定材料、摩擦、指尖几何、命令开度和保持判据，保留配对动作日志。若关心触觉或闭环安全，还需单独量化接触力/压力时间序列和恢复能力。

## 局限

报告是研发方自测，覆盖特定的两指夹爪、四种物体和开环二元结果，不能据此推定任意软体任务、接触力曲线或 G1 真机性能。发布和基准原文已公开，但尚未核实可下载的新版引擎源码、发行包或逐次试验原始日志；无法独立复现实测，RSI 仍是用途而非已验证能力。

## 关联

- [VLOA / Visics](./roboscience-vloa.md)：使用仿真数据的具身模型栈；与产生数据的物理引擎分开。
- [Newton](./newton-physics.md) 与 [水弹性触觉仿真](./tactilesim-newton.md)：用于对照求解器和触觉建模；Newton VBD 与 MuJoCo Warp 后端不能混称。
- [机器人仿真集成](../methods/robot-simulation-integration.md) 与 [工程仿真工作流](../methods/engineering-simulation-workflow.md)：如何定义场景、接口、测试与验收。
- [操作任务](../tasks/manipulation.md) 与 [移动操作](../tasks/loco-manipulation.md)：把抓取、装配、携物和全身接触放回各自任务约束。

## 参考来源

- [RoboScience 新一代发布全文](https://www.robosci.com/en/roboscience-introduces-robomirage-a-general-purpose-physics-engine-for-recursive-self-improvement-in-embodied-ai/)
- [RoboScience 仿真-真机抓取基准全文](https://www.robosci.com/robomirage-%E4%BB%BF%E7%9C%9F-%E7%9C%9F%E6%9C%BA%E6%8A%93%E5%8F%96%E5%9F%BA%E5%87%86%E6%B5%8B%E8%AF%95%E6%8A%A5%E5%91%8A/)
- [一手资料归档和核对范围](../../sources/sites/roboscience-robomirage-2026.md)

## 继续阅读

先读抓取报告 §1 与 §4，弄清同一对齐命令如何得到四格计数；再读 [Sim2Real](../concepts/sim2real.md)，区分重放一致、闭环仿真迁移和真机泛化。
