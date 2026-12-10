---
type: entity
title: Gen-HumanWholeBody（简智机器人全身操作数据集）
project_id: gen-human-whole-body
project: https://huggingface.co/datasets/genrobot2025/Gen-HumanWholeBody
tags: [dataset, human-motion, whole-body, genrobot, jzrobot, imitation-learning]
summary: "简智机器人的全身操作数据集：600 小时、15,943 个 episode、6 路 RGB + 全身/手部跟踪，全身重建 MPJPE 约 3 cm；许可标注为 other，条款未公开。"
updated: 2026-11-18
status: complete
institutions:
  - jzrobot
related:
  - ./gen-human-ego-dataset.md
  - ../concepts/motion-retargeting.md
sources:
  - ../../sources/datasets/gen-human-whole-body-genrobot.md
  - ../../sources/sites/genrobot-open-dataset.md
original: ../../sources/datasets/gen-human-whole-body-genrobot.md
---

# Gen-HumanWholeBody（全身操作数据集）

## 一句话定义

Gen-HumanWholeBody 是简智机器人发布的全身操作数据集，官方门户标注 **600 小时**及重建 **MPJPE 约 3 cm**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPJPE | Mean Per Joint Position Error | 关节点平均位置误差 |
| HF | Hugging Face | 数据集托管平台 |
| IL | Imitation Learning | 从示范中学习动作的模仿学习 |

## 为什么重要

全身操作示范可为全身运动学习与人类技能向机器人迁移提供研究素材；实际使用时还需要处理人和机器人形态差异，参见[运动重定向](../concepts/motion-retargeting.md)。同机构的 [Gen-HumanEgo](./gen-human-ego-dataset.md) 主要面向第一视角手部与场景数据，两者应按各自数据卡确认模态后选用。

## 数据与使用边界

| 项目 | 官方信息（门户与 Hugging Face 数据卡） |
|------|--------------|
| 规模 | 600 小时、15,943 个 episode、26 个领域；Hugging Face 页面于 2026-10-29 显示总文件大小 8.79 TB |
| 模态 | 6 路 RGB（1600 × 1300，30 FPS）、VIO、手部跟踪、全身跟踪与任务/子任务标注；mcap 格式 |
| 重建精度 | 全身 MPJPE 约 3 cm（上身约 2 cm、下身约 3.5 cm），由专有 DFM 重建 |
| 许可证 | 数据卡标注 `license: other`，未给出许可文本；商用或再分发前需向官方确认 |
| 获取 | [Hugging Face 数据集](https://huggingface.co/datasets/genrobot2025/Gen-HumanWholeBody)，无访问门槛 |
| 代码 | 官方数据门户未列出本数据集专属训练代码 |

重定向就绪度：数据是人体全身轨迹，不是机器人关节指令，迁移时应检查坐标系、身体形态和接触约束，见[运动重定向](../concepts/motion-retargeting.md)。精度数字来自官方对 DFM 的自评，官方文章介绍真值由同步的第一视角设备及多台第三视角相机产生；其测试集细节未在数据卡中说明。

### 数据流水线

```mermaid
flowchart LR
  CAP["DAS-Ego 与多视角同步采集\n6 路 RGB（1600x1300 · 30 FPS）+ 第一/第三视角监督真值"] --> TRACK["模态与跟踪信号\nVIO · 手部跟踪 · 全身跟踪"]
  TRACK --> DFM["专有 DFM 全身重建\n全身 MPJPE 约 3 cm（上身 2 cm / 下身 3.5 cm）"]
  DFM --> MCAP["mcap 格式封装\nvio · handtracking · body_track · task / sub_task · annotation_v2"]
  MCAP --> HF["Hugging Face 数据集\n600 小时 · 15,943 episode · 26 领域"]
  HF --> RET["下游运动重定向\n检查坐标系 · 身体形态与接触约束"]
```

## 核心机制

简智机器人的全身操作数据集：600 小时、15,943 个 episode、6 路 RGB + 全身/手部跟踪，全身重建 MPJPE 约 3 cm；许可标注为 other，条款未公开。

## 源码运行时序图

**不适用**：本节点记录数据集本体规格、采集传感器配置、标注格式与使用许可，未伴随需独立编排的官方可运行策略/仿真源码实现（若含第三方引用工具链亦不冒充数据集本体源码）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Gen-HumanEgo](./gen-human-ego-dataset.md)
- [运动重定向](../concepts/motion-retargeting.md)
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — 全身/手部人体轨迹需先做坐标与形态映射，不能直接作为机器人关节命令。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md) — 全身操作数据的下游需同时验证身体移动、手部交互与接触约束。

## 参考来源

- [Gen-HumanWholeBody 数据集资料归档](../../sources/datasets/gen-human-whole-body-genrobot.md)
- [GenRobot 开放数据门户归档](../../sources/sites/genrobot-open-dataset.md)

## 推荐继续阅读

- [官方数据门户](https://www.genrobot.ai/data/open-dataset)
- [Hugging Face 数据集](https://huggingface.co/datasets/genrobot2025/Gen-HumanWholeBody)
- [官方全身数据技术文章](https://www.gen-robot.org/blog/whole-body)
