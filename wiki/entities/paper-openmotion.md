---
type: entity
project_id: openmotion
arxiv: "2612.47947"
project: https://fortuneailab.com/blog/openmotion/
code: https://github.com/Philip-Niu/OpenMotion
tags: [paper, locomotion, control, humanoid, benchmark, sim2real, open-source]
status: complete
updated: 2027-01-01
summary: "OpenMotion 统一足式运控的本体、动作语义、时钟和评测合同，8双足4500仿真试验及G1参考训练配方可用于诊断对比。"
sources:
  - ../../sources/papers/openmotion-arxiv-2612-47947.md
  - ../../sources/sites/openmotion-project.md
  - ../../sources/repos/openmotion.md
original:
  - ../../sources/papers/openmotion-arxiv-2612-47947.md
  - ../../sources/sites/openmotion-project.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ./paper-supermimic.md
---

# OpenMotion：足式机器人统一运控合同与可复测评测

[论文](https://arxiv.org/abs/2612.47947) · [项目](https://fortuneailab.com/blog/openmotion/) · [代码](https://github.com/Philip-Niu/OpenMotion)

## 一句话定义

OpenMotion 将本体、控制器、任务与记录解耦，把关节顺序、动作单位、频率、执行边界和成功判据写成明确合同，使可重复运控比较更接近工程验收。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OL | Open Loop | 预置速度命令，仍有底层反馈 |
| CG | Corridor Guidance | 外部航向和横向漂移纠偏 |
| CoT | Cost of Transport | 单位重量距离正机械功 |
| RMSE | Root Mean Square Error | 跟踪误差 |
| MPC | Model Predictive Control | 模型预测控制 |
| PD | Proportional Derivative | 比例微分伺服 |

## 为什么重要

关节数组长度正确并不意味着轴序、单位或时钟正确。单一“没摔倒”也不能代表完成导航。OpenMotion 的三部分将34平台/55方法分类、执行验证和条件匹配的实验联接；分类登记不表示方法已有可运行实现。

## 核心机制

```mermaid
flowchart TD
    A["Zoo 本体与控制方案合同"] --> B["注册和模型语义预检"]
    B --> C["控制器适配 输入与动作语义"]
    C --> D["整数周期运行与物理后端"]
    D --> E["状态 接触 命令与终止记录"]
    E --> F["回放 重执行与指标对比"]
    F --> G["Study 选择任务适配的配方"]
```

- 区分动作绝对角、相对home偏置、速度、力矩；按命名关节匹配，控制周期必须为物理步的正整数倍。当前通用实现支持三种typed动作，复杂变阻抗另用专用adapter。
- 注册、step-0预检、闭环重执行三个层级；作者25故障全部拒绝，Windows/Linux 112数组中96逐位相等、最大差5.7e-9，并非跨任意引擎位级确定。
- 六任务统一20s及以躯干高H缩放速度、走廊、距离，留出50种子每任务。OL与CG权重相同只改外层命令；CoT为正机械功/重量距离，不是电能效率。

## 实验与评测对比

| 控制器/模式 | 通过率（6任务） | 代表性边界 |
|---|---:|---|
| T1 Playground OL→CG | 0/300→245/300 | 平地两模式均全直立，纠偏后50/50过 |
| G1 AGILE CG | 216/300 | 粗糙13/50 |
| G1 Playground CG | 95/300 | 粗糙45/50 |
| MicroDuck CG | 18/300 | 全300/300直立 |

总计4500仿真回合；同 G1 NMPC比较中全身60Hz vs 质心80Hz同时改变模型和频率，不能归因为单一因素。PPO 20M vs98.3M步存活0/160→148/160；平地盲走37/40、.208m/s，height map39/40但误差.295。

SuperMimic 单片2.56M transitions控制消融：想象H8→16→32，关节误差.151→.077→.038rad（降74.5%）；Hwm=2/4/8对应 .036/.038/.073rad。使用H32、Hwm4、4步历史、uniform、GenCoord，第一片15/15、.036rad、root .104m；再训第二片15/15、.068rad（H8 5/15），额外四片各5/5，**逐片独立训练，不是单策略泛化**。参考配方固定真实转移量却增加想象计算成本，不能说同算力。

## 工程实践与代码验证

```mermaid
sequenceDiagram
    participant R as run CLI
    participant C as Controller
    participant S as RobotSession
    participant B as Bundle
    R->>S: 模型与动作模式预检
    S->>C: seeded reset 和 observe
    C->>S: typed joint command
    S-->>R: observation 和 trace
    R->>B: bundle-export 和 bundle-check
    B->>R: bundle-run 重执行
    R->>B: compare 每数组
```

独立运行固定最新源码 d13e33f4 的 Table6 聚合（15配置90cells 4500试验）及2个原作者回归，全部通过。MuJoCo3.11本地小fixture双seed每13字段回放逐元素完全一致。未重跑G1训练、4500个原始试验或论文全部618项核心测试；公开核心代码及配方，第三方权重/模型和逐回合原始轨迹不包含。

## 结论

先核对物理接口，再做条件匹配的基准，输出通过率、跌倒率、跟踪、正机械功和调用耗时等独立指标。可以用此组织 G1 部署验收，既不把直立当作任务完成也不把单次推理延迟当完整控制周期。训练H、动力学监督Hwm和历史长度须分别选取。

## 局限与风险

全部仿真，未验证真机延迟与接触、硬件温升等。不同控制家族任务和频率并不完全一致；公开摘要只能重算聚合表，不能重建逐回合数据或配对统计。外部机器人和检查点按各自授权获取。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照足式运动任务的控制接口、成功判据与训练条件。
- [Whole-body motion tracking](../methods/whole-body-motion-tracking.md)、[Sim2Real](../methods/sim2real-transfer-workflow.md)
- [RL](../methods/reinforcement-learning.md)、[Locomotion](../tasks/locomotion.md)
- [SuperMimic](./paper-supermimic.md)
- [RL locomotion 路线](../../roadmap/depth-rl-locomotion.md)

## 推荐继续阅读

- [原文全文](https://arxiv.org/html/2612.47947v1)
- [官方 Table6 复算脚本](https://github.com/Philip-Niu/OpenMotion/tree/d13e33f4a00a74a9b6366a86a4d079888b54500c/benchmarks/six_tasks)

## 参考来源

- [论文通读归档](../../sources/papers/openmotion-arxiv-2612-47947.md)
- [官方项目](../../sources/sites/openmotion-project.md)
- [代码审读与验证](../../sources/repos/openmotion.md)
