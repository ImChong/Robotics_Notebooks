---
type: entity
project_id: cando-residual-rl
tags:
  - paper
  - reward-model
  - policy-learning
status: complete
updated: 2027-01-02
arxiv: "2611.04543"
project: https://cando-rl.github.io/
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-181.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-181.md
  - ../../sources/papers/cando_residual_rl_arxiv_2611_04543.md
  - ../../sources/sites/cando-residual-rl.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "CANDO（arXiv:2611.04543）：把噪声方向调整与动作残差结合，保留生成式策略先验并进行在线改进；以保守价值估计和门控执行约束探索，适合残差强化学习研究。"
authors:
  - "Zeyu Gao"
  - "Chengkai Hou"
  - "Chaoyue Li"
  - "Zhuangzhe Wu"
  - "Jiaming Liu"
  - "Yao Mu"
  - "Peng Jia"
  - "Li Zhang"
  - "Shanghang Zhang"
---

# CANDO（arXiv:2611.04543）

**CANDO**（*CANDO: Conservative Action-Noise Directional Optimization for Residual Reinforcement Learning*，[arXiv:2611.04543](https://arxiv.org/abs/2611.04543)，[项目页](https://cando-rl.github.io/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「奖励学习与策略后训练」组。

> 署名核对（2027-01-02）：[arXiv:2611.04543v1 作者元数据](https://arxiv.org/abs/2611.04543v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**把噪声方向调整与动作残差结合，保留生成式策略先验并进行在线改进；以保守价值估计和门控执行约束探索，适合残差强化学习研究。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CANDO | CANDO: Conservative Action-Noise Directional Optimization for Residual Reinforcement Learning | 本文方法 / 基准的简称 |

## 为什么重要

- 在噪声与动作空间共同微调策略。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.04543](https://arxiv.org/abs/2611.04543) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 把噪声方向调整与动作残差结合，保留生成式策略先验并进行在线改进；以保守价值估计和门控执行约束探索，适合残差强化学习研究。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["生成式策略先验"] --> B["噪声方向优化与动作残差生成"]
    C["保守价值估计"] --> D["门控执行约束在线探索"]
    B --> D
    D --> E["在线残差强化学习策略更新"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**在噪声与动作空间共同微调策略：把噪声方向调整与动作残差结合，保留生成式策略先验并进行在线改进；以保守价值估计和门控执行约束探索，适合残差强化学习研究。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：把噪声方向调整与动作残差结合，保留生成式策略先验并进行在线改进；以保守价值估计和门控执行约束探索，适合残差强化学习研究。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

保持初始生成策略一致，分开报告残余学习成本与基础模型训练。

## 局限与风险

结果依赖已有生成策略，不能视为从零学习。

### 原文核对：证据与适用边界

CANDO 在冻结生成策略的噪声空间优化轻量残余，方向性约束控制对原行为先验的偏离。

结果依赖已有生成策略，不能视为从零学习。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-181.md)

- [cando_residual_rl_arxiv_2611_04543.md](../../sources/papers/cando_residual_rl_arxiv_2611_04543.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.04543](https://arxiv.org/abs/2611.04543)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.04543)
- [项目页](https://cando-rl.github.io/)
