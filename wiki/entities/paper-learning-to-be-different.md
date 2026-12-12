---
type: entity
project_id: learning-to-be-different
tags:
  - paper
  - vla
  - policy-learning
status: complete
updated: 2026-12-12
arxiv: "2610.27194"
project: https://al3cl1.github.io/robotics-score-decorrelation/
code: https://github.com/Al3cL1/decorrelation_release
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../methods/diffusion-policy.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-384-learning-to-be-different.md
  - ../../sources/papers/learning_to_be_different_arxiv_2610_27194.md
  - ../../sources/repos/learning_to_be_different.md
  - ../../sources/sites/learning-to-be-different.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "Learning to Be Different（arXiv:2610.27194）：对各组件的噪声预测加入去相关损失，减少多个组件重复学习同一动作；多基准和真机检验支持分工效果，但惩罚过强会损害任务成功率。"
original: ../../sources/papers/health-next500-384-learning-to-be-different.md
---

# Learning to Be Different（arXiv:2610.27194）

**Learning to Be Different**（*Learning to Be Different: Component Specialization for Compositional Diffusion Policies*，[arXiv:2610.27194](https://arxiv.org/abs/2610.27194)，[项目页](https://al3cl1.github.io/robotics-score-decorrelation/)，[代码](https://github.com/Al3cL1/decorrelation_release)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「策略学习与 VLA」组。

## 一句话定义

**对各组件的噪声预测加入去相关损失，减少多个组件重复学习同一动作；多基准和真机检验支持分工效果，但惩罚过强会损害任务成功率。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Learning to Be Different | Learning to Be Different: Component Specialization for Compositional Diffusion Policies | 本文方法 / 基准的简称 |

## 为什么重要

- 让组合扩散策略真的形成分工。
- 开源结论：**已开源**（步骤 2.5，2026-10-31）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.27194](https://arxiv.org/abs/2610.27194) |
| **开源** | **已开源** |
| **要点** | 对各组件的噪声预测加入去相关损失，减少多个组件重复学习同一动作；多基准和真机检验支持分工效果，但惩罚过强会损害任务成功率。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`Al3cL1/decorrelation_release`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as Al3cL1/decorrelation_release
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Learning to Be Different 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让组合扩散策略真的形成分工：对各组件的噪声预测加入去相关损失，减少多个组件重复学习同一动作；多基准和真机检验支持分工效果，但惩罚过强会损害任务成功率。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：对各组件的噪声预测加入去相关损失，减少多个组件重复学习同一动作；多基准和真机检验支持分工效果，但惩罚过强会损害任务成功率。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

对策略分解同时报告原子能力和组合能力；记录跨种子离散与组合协议。

## 局限与风险

§5 明确去相关惩罚仍有结构限制，不能保证任意强耦合目标都可组合。

## 一手资料复核

表 2 对 RLBench 与 RoboCasa 原子技能按 10 个种子报告成功率；与表 1 二维导航的分解及去相关量不同，原子技能成功也不等于复合任务成功。

§5 明确去相关惩罚仍有结构限制，不能保证任意强耦合目标都可组合。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [diffusion-policy](../methods/diffusion-policy.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-384-learning-to-be-different.md)

- [learning_to_be_different_arxiv_2610_27194.md](../../sources/papers/learning_to_be_different_arxiv_2610_27194.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.27194](https://arxiv.org/abs/2610.27194)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.27194)
- [项目页](https://al3cl1.github.io/robotics-score-decorrelation/)
- [https://github.com/Al3cL1/decorrelation_release](https://github.com/Al3cL1/decorrelation_release)
