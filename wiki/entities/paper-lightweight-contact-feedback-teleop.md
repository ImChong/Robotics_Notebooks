---
type: entity
project_id: lightweight-contact-feedback-teleop
tags:
  - paper
  - humanoid
  - locomotion
status: complete
original: ../../sources/papers/lightweight_contact_feedback_teleop_arxiv_2610_24257.md
updated: 2026-12-12
arxiv: "2610.24257"
project: https://xrt-teleop.github.io
related:
  - ../tasks/locomotion.md
  - ../concepts/motion-retargeting.md
  - ../concepts/sim2real.md
  - ../tasks/teleoperation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
sources:
  - ../../sources/papers/lightweight_contact_feedback_teleop_arxiv_2610_24257.md
  - ../../sources/sites/lightweight-contact-feedback-teleop.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "Lightweight Contact Feedback Teleop（arXiv:2610.24257）：XRT为双人双人形协作提供指尖振动与声音接触提示；配对实验中振动更受认可，但完成时间和失败率未检出条件差异，练习效应不可忽视。"
---

# XRT：双人双人形遥操作的轻量接触反馈 / Evaluating Lightweight Contact Feedback in Dual-Operator Collaborative Humanoid Teleoperation

**Lightweight Contact Feedback Teleop**（*Evaluating Lightweight Contact Feedback in Dual-Operator Collaborative Humanoid Teleoperation*，[arXiv:2610.24257](https://arxiv.org/abs/2610.24257)，[项目页](https://xrt-teleop.github.io)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「人形与腿足控制」组。

## 一句话定义

**XRT为双人双人形协作提供指尖振动与声音接触提示；配对实验中振动更受认可，但完成时间和失败率未检出条件差异，练习效应不可忽视。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Lightweight Contact Feedback Teleop | Evaluating Lightweight Contact Feedback in Dual-Operator Collaborative Humanoid Teleoperation | 本文方法 / 基准的简称 |

## 为什么重要

- 遥操作触觉更易懂，不等于完成更快。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-01）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  A["操作员：Quest 3 无标记身体/手部追踪（84 骨骼，最高 90 Hz，WebRTC）"] --> B["笔记本 60 Hz：SEW-Mimic 闭式几何求解器解每臂 7 个关节"]
  B --> C["关节目标 500 Hz（DDS）；手指角度 50 Hz（Modbus）；头部偏航/俯仰驱动颈部"]
  C --> D["Unitree G1 + Inspire 触觉皮肤手，跪姿固定躯干，仅臂/手/颈受控"]
  D --> E["ZED Mini 立体视频 60 fps → 操作员头显（约 57 ms 玻璃到玻璃）"]
  D --> F["触觉皮肤 12 个区域：取峰值/均值，减基线，噪声门限，按 ADC 范围归一化"]
  F --> G["120 Hz 传到头显，量化为四档接触等级（轻/中/高/最大）"]
  G --> H["TactGlove 振动：对应手指在档位变化时发一次脉冲"]
  G --> I["开放式耳机声化：纯五度音阶按手指定音高，八度/响度表示等级"]
  H --> J["操作员"]
  I --> J
  E --> J
  K["主笔记本经 TCP 广播研究动作，共享时刻（0.8 s 后）在对端站点同步执行"] --> D
  L["两机器人共同抬起并翻转同一箱体；同步记录关节、触觉、视频、反馈事件、延迟"]
  D --> L
```

图依据：论文 §III-B 至 §III-E / Fig.1、Fig.2、Table I。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.24257](https://arxiv.org/abs/2610.24257) |
| **开源** | **项目页未列 GitHub** |
| **要点** | XRT为双人双人形协作提供指尖振动与声音接触提示；配对实验中振动更受认可，但完成时间和失败率未检出条件差异，练习效应不可忽视。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**暂无可核对的 XRT 实现。** 论文末尾给出的站点指向研究录像等材料；原归档未发现代码链接，本次未能直接重开页面。不能把系统描述或实验录像当作源码。

## 工程实践

统一输入是机器人指尖触肤事件；按第 III 节分别用手指局部振动和开放式声音编码显示。回放时还要核对日志是否按试验条件真的发出了反馈；作者核对 256/256 个机器人记录片段条件一致。不要把触肤等级读成精确外力。

## 实验与评测

16 组搭档（32 人）以交叉平衡顺序完成四条件的箱体翻转。表 II 中 18 人将振动加视觉列为最有效，声音加视觉为 0 人。混合模型没有检出完成时间条件效应（p=.55），失败次数为 2、3、2、1（每组条件 32 次）；这不是等效结论。同批次重复练习有明显影响。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**遥操作触觉更易懂，不等于完成更快：XRT为双人双人形协作提供指尖振动与声音接触提示；配对实验中振动更受认可，但完成时间和失败率未检出条件差异，练习效应不可忽视。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：XRT为双人双人形协作提供指尖振动与声音接触提示；配对实验中振动更受认可，但完成时间和失败率未检出条件差异，练习效应不可忽视。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 局限与风险

只有一个协同翻箱任务和一种开放式声化设计；每个搭档每条件只有 2 次试验，总计 120/128 次成功，成功率接近上限。口头协作、触肤范围、晕动症及拇指硬件变化限制归因，不能把主观可理解性扩展成安全收益。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [motion-retargeting](../concepts/motion-retargeting.md)
- [sim2real](../concepts/sim2real.md)
- [teleoperation](../tasks/teleoperation.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [lightweight_contact_feedback_teleop_arxiv_2610_24257.md](../../sources/papers/lightweight_contact_feedback_teleop_arxiv_2610_24257.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.24257](https://arxiv.org/abs/2610.24257)
- [arXiv PDF](https://arxiv.org/pdf/2610.24257)：已通读方法部分（实验与附录以略读为准）：XRT 系统（重定向、接触信号与两种反馈显示、锁步控制）与用户研究设计（§III、§IV）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.24257)
- [项目页](https://xrt-teleop.github.io)
