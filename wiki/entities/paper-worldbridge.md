---
type: entity
project_id: worldbridge
tags:
  - paper
  - world-model
  - memory
status: complete
updated: 2026-11-03
arxiv: "2610.40748"
project: https://worldbridge-jd.github.io/
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
original:
  - ../../sources/papers/worldbridge_arxiv_2610_40748.md
sources:
  - ../../sources/papers/worldbridge_arxiv_2610_40748.md
  - ../../sources/sites/worldbridge.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "WorldBridge（arXiv:2610.40748）：WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。"
---

# WorldBridge（arXiv:2610.40748）

**WorldBridge**（*WorldBridge: Bridging Video and Action for Task Generalization in World Action Models*，[arXiv:2610.40748](https://arxiv.org/abs/2610.40748)，[项目页](https://worldbridge-jd.github.io/)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「世界模型、记忆与交互」组。

## 一句话定义

**WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WorldBridge | WorldBridge: Bridging Video and Action for Task Generalization in World Action Models | 本文方法 / 基准的简称 |

## 为什么重要

- 新任务视频如何转成可执行动作。其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.40748](https://arxiv.org/abs/2610.40748) |
| **开源** | **项目页未列 GitHub** |
| **要点** | WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。 |
| **文内指标** | 公众号转述：其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。 |

### 方法流程图

```mermaid
flowchart LR
    A["任务视频观测与新任务视觉输入"] --> B["视频专家模块"]
    B --> C["结构化注意力桥接"]
    C --> D["动作专家模块"]
    D --> E["生成可执行机器人动作 (支持新任务迁移)"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

**原文核对：** 表 2 固定域内数据，增加 550 个域外视频而不增加域外动作标签使 OOD 成功率 25.07%→55.90%；再加每任务 1 条动作示范达到 70.70%。

- 公众号转述：其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**新任务视频如何转成可执行动作：其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

复测先冻结域内数据与分割，再单独增加域外视频或域外动作标签；测部署时应把表 8 热机模型调用耗时和实际处理通信频率分开报告。

## 局限与风险

同任务的域外视频不等于策略完全没接触该任务；数据构成、平台和执行路径都影响结果，仿真消融不等于真机同幅增益。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [vla](../methods/vla.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [worldbridge_arxiv_2610_40748.md](../../sources/papers/worldbridge_arxiv_2610_40748.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2610.40748](https://arxiv.org/abs/2610.40748)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.40748)
- [项目页](https://worldbridge-jd.github.io/)
