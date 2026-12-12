---
type: entity
tags:
  - paper
  - vla
  - rl
  - simulation
  - reward-learning
status: complete
updated: 2026-12-12
arxiv: "2609.21767"
code: https://github.com/rapid-vlm/rapid-vlm-rl
related:
  - ../overview/contact-rich-sim-10-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/rapid_vlm_rl_arxiv_2609_21767_fulltext_audit_20261212.md
  - ../../sources/papers/rapid_vlm_rl_arxiv_2609_21767.md
  - ../../sources/repos/rapid-vlm-rl.md
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "RAPID（arXiv:2609.21767）：GPU 并行 rollout + 单请求偏好标注 + 代表性图像采样 + 自动奖励稳定化；5 个 IsaacLab Franka 任务平均训练 9.18h→3.13h，全组件 1.15h、896 次 API 调用。"
original:
  - ../../sources/papers/rapid_vlm_rl_arxiv_2609_21767_fulltext_audit_20261212.md
---

# RAPID（arXiv:2609.21767）

**RAPID**（*Scaling Vision-Language Reward Learning for Robot Manipulation in Parallel Simulation*，[arXiv:2609.21767](https://arxiv.org/abs/2609.21767)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)（策展档位：**深读**）。

## 一句话定义

**GPU 并行 rollout + 单请求偏好标注 + 代表性图像采样 + 自动奖励稳定化；5 个 IsaacLab Franka 任务平均训练 9.18h→3.13h，全组件 1.15h、896 次 API 调用。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习 |
| SR | Success Rate | 任务成功率 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |
| WAM | World-Action Model | 联合未来观测与动作的策略 |

## 为什么重要

- 公众号将本文归入「接触丰富操作为何总在仿真里失真」专题；深读档位。
- **作者：** Lobna Joualy、Eric Demeester、Nikolaos Tsiogkas。**代码状态：** 论文声明公开地址，但本轮未能匿名读取，未核实当前可用性。
- VLM 奖励 RL 的瓶颈常在标注吞吐而非策略网络；RAPID 把 rollout、标注、采样与更新统一调度。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.21767](https://arxiv.org/abs/2609.21767) |
| **开源** | **已开源** |
| **策展摘要** | GPU 并行 rollout + 单请求偏好标注 + 代表性图像采样 + 自动奖励稳定化；5 个 IsaacLab Franka 任务平均训练 9.18h→3.13h，全组件 1.15h、896 次 API 调用。 |

## 源码核对边界

[论文给出的 GitHub 地址](https://github.com/rapid-vlm/rapid-vlm-rl) 本轮匿名访问未返回可读取代码，因此不画仓库运行时序。方法流程图仅依据论文。

## 实验与评测

- 作者报告完整配置平均最终成功率 98.7%、训练耗时 1.15 小时、每轮 API 调用 896 次；串行基线为 86.3%、9.18 小时、19,840 次。比较对象是五项 Franka Panda 仿真任务。
- 读法：先确认任务设定（仿真/真机、传感器、成功定义）再对比 headline 数字。

## 与其他工作对比

> 本页为清单级摘要，下表只做**定位对照**；数字未与下列各页核对同一评测协议，不可横比。

| 对照 | 差异读法 |
|------|----------|
| [RAPID](./paper-rapid-vlm-rl.md) | 同专辑 **深读** 档：并行仿真 + VLM 奖励管线，关注训练吞吐与 API 成本 |
| [CRISP](./paper-crisp.md) | 同专辑 **跟进** 档：接触仿真几何与求解器，关注 peg-in-hole/装配物理准确性 |
| [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md) | 同批次横向对照入口：本文列 **深读** 档位 |

## 结论

**RAPID 代表「深读」档位的 vla 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**已开源**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [RAPID](./paper-rapid-vlm-rl.md) / [GALA](./paper-gala.md) / [CRISP](./paper-crisp.md) 形成「并行奖励 → 跨形态表征 → 接触仿真」阅读链。
3. 若做工程选型，先对齐传感器栈、仿真器与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 关联页面

- [contact-rich-sim-10-papers-technology-map](../overview/contact-rich-sim-10-papers-technology-map.md)
- [sim2real](../concepts/sim2real.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 工程实践

复核时固定 1M 环境步、VLM、任务和硬件，先看同为双阶段提示的 9.18 h 对 3.13 h，再看全部组件启用的 1.15 h。最终比较包含标注提示、更新频率、奖励停训与视觉选样共同变化，不能把 8 倍加速全部归给并行环境。

## 局限与风险

五项 Franka Panda 都在 IsaacLab 中，作者报告平均最终成功率 86.3%→98.7%、每轮 API 调用总数 19,840→896；不能外推到实机或按当前 API 单价推算费用。论文公布链接但本轮未获得可读源码，旧的通用入口时序不能作为实现证据。

## 参考来源
- [rapid_vlm_rl_arxiv_2609_21767.md](../../sources/papers/rapid_vlm_rl_arxiv_2609_21767.md)
- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)
- [arXiv:2609.21767](https://arxiv.org/abs/2609.21767)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.21767)
- [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md)
