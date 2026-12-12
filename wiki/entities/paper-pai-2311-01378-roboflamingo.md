---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2311.01378"
summary: "在预训练 OpenFlamingo 的跨注意力上适配机器人语言条件模仿，再用历史聚合动作头输出连续控制。"
related:
  - ../methods/imitation-learning.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/pai-audit-2311-01378.md
sources:
  - ../../sources/papers/pai-audit-2311-01378.md
  - ../../sources/papers/pai_awesome_2311_01378_roboflamingo.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# RoboFlamingo：用视觉语言模型学习机器人模仿 | Vision-Language Foundation Models as Effective Robot Imitators

## 一句话定义

在预训练 OpenFlamingo 的跨注意力上适配机器人语言条件模仿，再用历史聚合动作头输出连续控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 预训视觉语言骨干 |
| ViT | Vision Transformer | 两路视觉编码器 |
| LSTM | Long Short-Term Memory | 可选历史建模动作头 |

## 为什么重要

同为 ABCD Lang、D 测试，文中重实现 RT-1 为 2.45；HULC Full 为 3.06，但训练数据许可范围不同，不能把所有差值归因于架构。

## 核心机制（归纳）

双视角图像经 ViT 和 Perceiver 压缩；冻结语言模型核心 transformer 层，在示范上更新视觉–语言融合中的交叉注意力，再由策略头把时间特征转为末端位姿变化与夹爪状态。

## 流程总览

```mermaid
flowchart LR
  A["主相机和腕部图像"]
  B["ViT 与 Perceiver 压缩"]
  C["OpenFlamingo 跨注意融合"]
  D["时序头输出控制"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Xinghang Li、Minghuan Liu、Hanbo Zhang 等 |
| arXiv | 2311.01378 |
| 原文 | [核对版本](https://arxiv.org/pdf/2311.01378v3) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

CALVIN 表1：ABCD 训练、D 测试，RoboFlamingo 五步成功率 66.0%、平均连续完成 4.09；ABC 训练、留出 D，五步 23.5%、平均 2.48；后者才考查未见环境。

## 与其他工作对比

同为 ABCD Lang、D 测试，文中重实现 RT-1 为 2.45；HULC Full 为 3.06，但训练数据许可范围不同，不能把所有差值归因于架构。

## 工程实践

固定视觉输入的主相机/腕相机、动作尺度和历史长度。分开报告逐步成功率和平均链长，并保留训练场景、测试场景与是否使用未配语言的图像数据。

## 源码运行时序图

[固定提交入口](https://github.com/RoboFlamingo/RoboFlamingo/blob/1475a07d043a62bb07ab11abfc71115bb72e2a16/robot_flamingo/eval/eval_utils.py)：Eval wrapper 的 rollout；并核对根 LICENSE 为 MIT。视觉语言骨干、权重和 CALVIN 数据另循上游条款。 本次静态核对，未执行训练、仿真或硬件。

```mermaid
sequenceDiagram
  participant E as 评估入口
  participant S as 仿真环境
  participant M as 策略
  E->>S: 初始化 CALVIN 与任务判分器
  E->>M: 重置策略状态并读当前帧
  loop 闭环评估
    S-->>M: 新观测
    M->>E: 动作缓存空时产出动作并取首个
    E->>S: env.step 更新观测，判分器检查子任务
  end
```

## 结论

在预训练 OpenFlamingo 的跨注意力上适配机器人语言条件模仿，再用历史聚合动作头输出连续控制。

- 复现时落实输入与协议：固定视觉输入的主相机/腕相机、动作尺度和历史长度。分开报告逐步成功率和平均链长，并保留训练场景、测试场景与是否使用未配语言的图像数据。
- 对外引用分清证据口径：CALVIN 表1：ABCD 训练、D 测试，RoboFlamingo 五步成功率 66.0%、平均连续完成 4.09；ABC 训练、留出 D，五步 23.5%、平均 2.48；后者才考查未见环境。
- 不外推超出原文的结论：CALVIN 是桌面仿真；表中使用挑选的检查点。改写语言测试不是全新动作或真机泛化。

## 局限与风险

CALVIN 是桌面仿真；表中使用挑选的检查点。改写语言测试不是全新动作或真机泛化。

## 关联页面

- [方法入口](../methods/imitation-learning.md)
- [任务或方法入口](../methods/vla.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2311-01378.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2311_01378_roboflamingo.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2311.01378v3)
- [官方源码](https://github.com/RoboFlamingo/RoboFlamingo)
