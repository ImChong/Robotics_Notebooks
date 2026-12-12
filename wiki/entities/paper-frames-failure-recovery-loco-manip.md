---
type: entity
tags:
  - paper
  - humanoid
  - loco-manipulation
  - vlm
status: complete
updated: 2026-12-12
project_id: frames-failure-recovery-loco-manip
arxiv: "2609.22538"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
original: ../../sources/papers/frames-failure-recovery-loco-manip_arxiv_2609_22538.md
sources:
  - ../../sources/papers/frames-failure-recovery-loco-manip_arxiv_2609_22538.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md
summary: "FRAMES（arXiv:2609.22538）：VLM 监控多视角时序+状态+接触证据；失败时结构化原因给恢复智能体+记忆复用。"
---

# FRAMES（arXiv:2609.22538）

**FRAMES**（*FRAMES: Failure Recovery And Monitoring of Embodied Skills for Humanoid Loco-Manipulation*，[arXiv:2609.22538](https://arxiv.org/abs/2609.22538)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)（2026-09-21–25）。

## 一句话定义

**VLM 监控多视角时序+状态+接触证据；失败时结构化原因给恢复智能体+记忆复用。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

- 语言规划选对技能仍可能在抓取/搬运阶段失败。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["多视角与状态"]
    N1["接触证据"]
    N2["VLM 时序监控"]
    N3["失败原因"]
    N4["恢复智能体"]
    N5["记忆复用"]
    N6["恢复执行"]
    N7["重新监控"]
    N0 --> N2
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N5 --> N4
    N4 --> N6
    N6 --> N5
    N6 --> N7
    N7 --> N2
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.22538](https://arxiv.org/abs/2609.22538) |
| **开源** | **待发布**（步骤 2.5，2026-09-28） |
| **方法摘要** | VLM monitor + structured failure reason + recovery agent with memory. |

## 源码运行时序图

**不适用**（截至 2026-09-28 未发布可运行官方代码或待核实）。

## 实验与评测

- 人形 loco-manip 技能监测恢复（Duke，以 PDF 为准）。
- 读法：先对齐任务设定、传感器与成功定义，再解读 headline 数字。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **待发布** — 部署前以项目页/arXiv 为准 |

## 工程实践

表 II 的五组各由 10 个成功和 10 个失败样本组成。48/50 个失败检出、46/50 个成功正确接受，共 94/100；技能结束后仍判进行中计为错误。这是预先构造的检测评测，不是实际部署的阳性预测值；规划与恢复模块没有端到端成功率。

## 结论

**FRAMES 把失败监测与恢复从规划层下沉到技能执行层。**

1. 开源：**待发布**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

作者只量化监控，未在同一协议中检验恢复动作的及时性或成功率；单独验证系统接管与执行后反馈。

## 关联页面

- [相关方法](../methods/agent-planning-feedback.md)
- [对应任务](../tasks/loco-manipulation.md)


- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [sim2real](../concepts/sim2real.md)

## 参考来源

- [frames-failure-recovery-loco-manip_arxiv_2609_22538.md](../../sources/papers/frames-failure-recovery-loco-manip_arxiv_2609_22538.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
- [arXiv:2609.22538](https://arxiv.org/abs/2609.22538)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.22538)
