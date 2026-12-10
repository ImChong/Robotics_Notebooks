---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, hardware]
status: complete
updated: 2026-12-10
summary: "NPU for edge."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_hardware_153_intel-neural-compute-stick.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_hardware_153_intel-neural-compute-stick.md
---

# Intel Neural Compute Stick

**Intel Neural Compute Stick** 收录于 awesome-physical-ai（aichr）**第 153/384** 条，分组 **Hardware & Actuation**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

NPU for edge.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| DoF | Degrees of Freedom | 臂/人形自由度口径 |
| ROS | Robot Operating System | 常用驱动与中间件 |

## 为什么重要

- NPU for edge.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 153/384 |
| 分组 | Hardware & Actuation |
| 来源清单 | aichr |
| 主链接 | <https://www.intel.com/content/www/us/en/developer/tools/neural-compute-stick.html> |

## 核心原理

NPU for edge.

该条目在 Physical AI 清单中的角色是 **hardware**，分组 **Hardware & Actuation**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.intel.com/content/www/us/en/developer/tools/neural-compute-stick.html> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 153/384)"] --> GRP["Hardware & Actuation (hardware)"]
    GRP --> ENT["Intel Neural Compute Stick"]
    ENT --> NPU["边缘神经网络处理器 (NPU for Edge)"]
    NPU --> ROS["端侧推理与机器人中间件接入 (ROS)"]
    ROS --> APP["物理智能部署与迁移 (VLA / Sim2Real)"]
    ENT -.->|"核对硬件与 SDK 状态"| DOC["官方入口 (intel.com)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [AI Model Compression and Inference Optimization · AI 模型压缩与推理优化](../methods/ai-model-compression.md)：该边缘 NPU 加速棒常依赖模型量化与图编译优化，以在低功耗机器人端侧满足推理约束。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：面向端侧视觉与感知模型的低延迟推理部署，可与该类边缘 NPU 硬件加速流程配合评估吞吐与功耗。

## 参考来源

- [`sources/repos/pai_awesome_hardware_153_intel-neural-compute-stick.md`](../../sources/repos/pai_awesome_hardware_153_intel-neural-compute-stick.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.intel.com/content/www/us/en/developer/tools/neural-compute-stick.html>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.intel.com/content/www/us/en/developer/tools/neural-compute-stick.html)
