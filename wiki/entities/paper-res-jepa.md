---
type: entity
status: complete
project_id: paper-res-jepa
arxiv: "2612.30832"
venue: arXiv
updated: 2026-12-22
tags: [paper, robotics, manipulation, sustech, ntu, singapore-management-university]
summary: "保留当前潜表示，仅以候选动作为条件预测它造成的变化，用于视觉目标闭环规划。"
sources:
  - ../../sources/papers/res-jepa_arxiv_2612_30832.md
original:
  - ../../sources/papers/res-jepa_arxiv_2612_30832.md
related:
  - ../methods/generative-world-models.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
  - paper-execworld.md
  - paper-gfc.md
---

# Res-JEPA：预测动作引起的潜表示残差｜Res-JEPA: Residual Prediction for Latent World Modeling

## 一句话定义

保留当前潜表示，仅以候选动作为条件预测它造成的变化，用于视觉目标闭环规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| JEPA | Joint-Embedding Predictive Architecture | 在潜空间预测结果 |
| ORAG | Observed Residual Action Grounding | 由观测残差反推实际动作 |
| PRAG | Predicted Residual Action Grounding | 由预测残差反推实际动作 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 南方科技大学、南洋理工大学、新加坡管理大学 |
| 作者 | Dongao Cai、Bohan Hou、Jiahua Dong、Jiuning Gu、Xianjing Han、Na Zheng、Jianfei Yang、Xuemeng Song |
| 原文 | [arXiv:2612.30832v1](https://arxiv.org/html/2612.30832v1) |

## 为什么重要

相同背景不需要每步重建；规划要能区分近似动作带来的细小而关键的物体位移。

## 核心原理

未来潜表示等于当前表示加预测残差。观测潜差和预测残差都监督实际执行动作；另一对目标分别解码当前物理状态及其变化，训练描述从视觉中构建，必要时含分割和深度。规划时滚动候选并比较潜空间目标距离。

### 流程总览

```mermaid
flowchart TD
  N0["图像编码与历史动作"]
  N1["残差预测"]
  N2["加回当前潜表示"]
  N3["比较目标图像表示"]
  N4["选动作并重规划"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## 工程实践

对同一组起点、规划预算和动作近邻复评，除最终成功外，记录实际最优候选与模型所选候选的差。不要把视觉提取训练标签当作部署必需的真值传感输入。

## 实验与评测

OGBench-Cube、Push-T、Reacher、Two-Room 平均 92.20%，Cube 95.40%。数字为作者报告，未独立复现。

## 与直接预测基线对比

关闭 PRAG/PTG 时，残差预测的成功率为 89.00%，直接预测为 88.80%。加入显式监督后两者差距更明显。解读这组消融时应按监督配置比较，分别评估残差结构与训练信号。

## 结论

保留当前潜表示，仅以候选动作为条件预测它造成的变化，用于视觉目标闭环规划。

- 动作候选应该能在潜残差上体现不同物理后果。
- 结构消融与监督消融应分开，不能把两者联合的收益归于残差一项。
- 固定规划器成本后再比较成功率及动作选择代价。

## 局限与风险

结果为模拟基准，不是四类真机。视觉描述有不同观测依赖；三轮规划评估不是三次独立训练，附录另外报告 Cube 训练种子。

原文与按标题检索均未确认有公开官方实现。

## 关联页面

- 方法：[生成式世界模型](../methods/generative-world-models.md)、[智能体规划与反馈](../methods/agent-planning-feedback.md)
- 任务：[机器人操作](../tasks/manipulation.md)
- 对照阅读：[ExecWorld](paper-execworld.md)、[GFC](paper-gfc.md)

## 参考来源

- [预印本一手资料归档](../../sources/papers/res-jepa_arxiv_2612_30832.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.30832v1)
