---
type: entity
tags: [roboscience, robotics, agentic, manipulation, cross-embodiment]
status: draft
updated: 2026-12-29
project_id: roboscience-dodopod
project: https://agent.models.robosci.com/
summary: "RoboScience EaaS 云端机器人控制台；公开报道着重自然语言技能创作和异构硬件适配。官方技术文档与实际运行尚待核验。"
original:
  - ../../sources/sites/roboscience-dodopod.md
sources:
  - ../../sources/sites/roboscience-dodopod.md
related:
  - ./roboscience-vloa.md
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
---

# Dodopod（咚咚包）· RoboScience 机器人技能创作平台

[官方控制台](https://agent.models.robosci.com/)由[RoboScience 原厂首页](https://www.robosci.com/en/)直接链接。首页将其归入具身智能即服务（EaaS）平台，而非公布一个新的独立 VLA 检查点。公开报道将发布日记为 2026-12-28。

| 机构 | 北京机科未来科技有限公司（RoboScience） |
|---|---|
| 类型 | 云端具身智能服务与技能创作平台 |
| 公开程度 | 官方产品入口可定位；技术文档、SDK、源码、权重未核验 |
| 当前证据 | 官方首页；媒体报道；未连接真机 |

## 一句话定义

以云端具身智能服务连接不同机器人硬件，将自然语言任务与可复用的低层操作能力组织成面向用户的技能工作流。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EaaS | Embodied-AI-as-a-Service | 原厂使用的云端具身智能服务定位 |
| HAL | Hardware Abstraction Layer | 报道提及的硬件抽象接口，具体规范未获得 |
| API | Application Programming Interface | 云端能力接口；具体调用契约尚未核验 |
| VLA | Vision-Language-Action | 可作为机器人技能的操作策略类别，不等同于云端编排层 |

## 为什么重要

具身系统的一个工程问题是如何让一个低层操作能力成为可发现、可组合、可移植的任务资源。Dodopod 是观察机器人云服务如何面向普通用户和开发者暴露这类能力的产品案例。它的产品定位应与单一模型的训练、仿真与真机成功率论证分开。

## 流程总览（已核验的公开产品边界）

仅据原厂首页绘制的服务边界示意。不是内部源码、传输协议或已经测量的实时控制链路；方框不指定 Visics 与世界模型之间的内部调用次序。

```mermaid
flowchart LR
  C["Dodopod 云控制台"] --> S["统一 EaaS 服务"]
  S --> M["Visics 基础模型"]
  S --> W["实时世界建模"]
  S --> A["操作 API"]
  S --- H["异构机器人硬件"]
```

### 公开报道描述的用户工作流（待一手文档验证）

| 环节 | 公开描述 | 需要验证的边界 |
|---|---|---|
| 示教 | 用自然语言表达想要的操作，并在尝试后纠正 | 纠正是改提示、任务程序、参数还是更新策略权重 |
| 复用 | 保存、共享已构建技能 | 技能的序列化格式、版本与适配条件 |
| 开发 | 将自训练的模型封装为技能供平台编排 | 模型运行位置、输入输出、失败和取消契约 |
| 本体适配 | 报道称可通过 HAL 对接新的本体 | 具体设备范围、标定、坐标系、频率与保护约束 |

这些能力不是已独立验证的实验结果。

## 源码运行时序图

**不适用（待核验）**：官方控制台返回 403，尚未获取可运行 Dodopod 源码、SDK 入口、HAL 与 Skill 规范。不能从产品宣传推断调用顺序。

## 工程实践

建议把它与 [Robot Agent Harness](../methods/robot-agent-harness.md) 的通用工程模型对照，独立核查技能调用前置条件、物理结果、超时与本地急停职责；这是一组建议验收项，不是平台已实现的功能清单。免费服务可用性与源码、商用许可及模型权重是互相独立的证据。

## 局限与风险

- 当前云端环境无法读取控制台与开发资料，因此不声称原文通读或完成真机复现。
- 媒体报道中的 SO ARM、xArm 与 xHand 示例不能推出对任意机器人的泛化或安全保证。
- 未获得控制频率、端到端延迟、成功率分布、软硬件兼容列表；不能将产品演示视作可验收的性能基准。
- 官方 Dodopod 源代码、模型及数据许可尚未核验；未使用登陆账号、API 或设备。

## 关联页面

- [RoboScience VLOA / Visics 技术栈](./roboscience-vloa.md)：同机构的通用操作模型与世界模型技术路线。
- [Robot Agent Harness](../methods/robot-agent-harness.md)：技能提议与低层执行之间的边界。
- [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md)：比较分层技能编排与直接策略输出。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)：Stage 2B 异构技能编排。

## 参考来源

- [原厂首页、控制台核验与报道线索归档](../../sources/sites/roboscience-dodopod.md)

## 推荐继续阅读

- [RoboScience 官方英文主页](https://www.robosci.com/en/)：区分 EaaS 产品层、Visics 和本体工程。
- [Dodopod 控制台](https://agent.models.robosci.com/)：待恢复访问后核查原厂操作指南与开发规范。
