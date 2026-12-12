---
type: entity
tags: [paper, workshop, hci, accessibility, cps]
status: complete
updated: 2026-12-12
arxiv: "2608.19422"
related:
  - ../tasks/manipulation.md
  - ../overview/vla-predict-grasp-9-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-194.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-194.md
  - ../../sources/papers/cps4all_arxiv_2608_19422.md
  - ../../sources/sites/cps4all-github-io.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md
summary: "CPS4All（arXiv:2608.19422）：UIST 2026 工作坊提案，整合可穿戴/机器人/XR/智能环境的无障碍与能力增强 CPS 议题；非算法性能论文。"
---

# CPS4All：无障碍与能力增强的赛博物理系统工作坊

**CPS4All**（*Cyber-Physical Systems for Accessibility and Ability Augmentation: Bridging Diverse Communities*；[arXiv:2608.19422](https://arxiv.org/abs/2608.19422)，[工作坊站](https://cps4all.github.io/)）为 **UIST Adjunct 2026** 工作坊提案：汇聚 HCI、AI、可穿戴、机器人、XR 与无障碍社区，讨论 **情境感知 CPS** 如何支持残障人士并增强感知、记忆、学习与移动能力。

## 一句话定义

**辅助机器人要从「能执行功能」走向「理解具体的人与情境」——这篇工作的贡献是跨社区议题框架，而非新操纵算法或基准 SOTA。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CPS | Cyber-Physical System | 赛博物理系统 |
| XR | Extended Reality | 扩展现实（AR/VR/MR） |
| HCI | Human–Computer Interaction | 人机交互 |
| UIST | ACM Symposium on User Interface Software and Technology | 界面软件技术研讨会 |

## 为什么重要

- 机器人 ingest 常忽略 **无障碍与终端用户建模**；本页标记专辑中唯一的社区/政策向条目。
- 与 [九篇技术地图](../overview/vla-predict-grasp-9-papers-technology-map.md) 中算法论文并列，提醒 **评价体系须同步升级**。

## 流程总览

```mermaid
flowchart TD
    T["五个议题（§2）<br/>Sensing and Modeling · Interaction Paradigms · End-User Adaptation · Real-World Evaluation · Privacy and Ethics"]
    A["赛前准备（§3.1）<br/>pre-workshop survey → 组成 4–6 人讨论组"]
    B["Opening and Icebreaker（30 min）"]
    C["Keynotes（90 min）"]
    D["Panel Discussion（45 min）"]
    E["Demo & Poster Session（60 min）"]
    F["Mixed-Group Design & Discussion（120 min）<br/>分组场景设计 → 全体汇报 → shared affinity-mapping"]
    G["Closing Session（20 min）"]
    H["赛后（§3.3）<br/>网站摘要 · 共享材料 · Discord · arXiv 公开报告"]
    T -.-> F
    A --> B --> C --> D --> E --> F --> G --> H
```

图依据：工作坊议程结构图（论文 §2 Topics、§3 Workshop Plan；会议顺序按 §3.2 各小节排列，T→F 的虚线表示分组环节围绕 §2 的议题展开）

## 核心信息

| 项 | 内容 |
|----|------|
| **形式** | UIST 2026 工作坊（2026-11-02，Detroit） |
| **机构** | MIT Media Lab、CMU、UC Berkeley、Rochester、HKUST 等 |
| **产出** | 公开报告 + 参与者持续交流渠道 |
| **开源** | **不适用**（无算法仓） |

## 核心原理

工作坊围绕五个议题组织：

1. **情境感知与用户建模** — 多样真实场景下的传感与解释。
2. **交互范式** —  situated assistance 与用户能动性。
3. **终端适配** — 能力、偏好与物理环境差异。
4. **真实世界评测** — 长期可用性与影响评估。
5. **隐私与伦理** — 日常空间中的安全与旁观者同意。

## 源码运行时序图

**不适用** — 工作坊提案，无可运行实现。

## 工程实践

| 项 | 建议 |
|----|------|
| 何时引用 | 讨论无障碍 CPS、辅助机器人产品伦理或跨学科工作坊议程 |
| 勿误用 | 不能当作操纵/VLA 算法对照基线 |
| 延伸 | 承接 UIST 2025「Accessible Cyber-Physical Activities」工作坊 |

## 实验与评测

**不适用（无量化实验）** — 工作坊提案不含算法实验与基准分数；其对「评测」的主张停留在议程层面：

| 项 | 内容 |
|----|------|
| **论文自带量化结果** | 无（无模型、无数据集、无榜单） |
| **主张的评测方式** | 真实场景长期可用性、终端用户参与式评估、隐私影响评估 |
| **可核查产出** | 工作坊后的公开报告与参与者交流渠道 |
| **勿用于** | 与专辑内算法论文同表比成功率／任何基准位次 |

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [专辑内 8 篇算法论文](../overview/vla-predict-grasp-9-papers-technology-map.md) | 给方法与量化指标；本文给议题框架，不可同表比较 |
| UIST 2025 无障碍活动工作坊 | 前序议程限于无障碍活动；本文扩展到可穿戴/机器人/XR |
| 通用操纵基准 | 以任务成功率为结果指标；本文关注情境理解与伦理 |

## 结论

**能力增强 CPS 的瓶颈在情境理解、评测与伦理，而不在单点操纵成功率。**

1. **跨社区议程** — 把分散的可穿戴/机器人/XR 研究焊成共享设计原则。
2. **非算法贡献** — 与专辑内 8 篇算法论文类型不同，阅读时期望应区分。
3. **真实部署** — 强调长期评测与终端参与，而非仿真 SR 刷榜。
4. **隐私默认** — 日常物理空间的旁观者同意是硬约束。
5. **持续产出** — 工作坊后公开报告可作为领域坐标。

## 局限与风险

- **无可复现代码或基准** — 不能支撑工程选型中的性能对比。
- **工作坊性质** — 具体技术路线需读分会场论文与 demo，非本文范围。

### 原文核对：证据与适用边界

文章把可穿戴、机器人、扩展现实及智能环境作为辅助能力的 CPS 设计空间，而非单一系统排行榜。

没有统一临床样本或跨辅助方案的受控收益比较。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [VLA·预测·抓取 9 篇技术地图](../overview/vla-predict-grasp-9-papers-technology-map.md)
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照辅助机器人与赛博物理系统在真实场景长期可用性评估和具身评测协议上的关注维度。

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-194.md)

- [cps4all_arxiv_2608_19422](../../sources/papers/cps4all_arxiv_2608_19422.md)
- [cps4all-github-io](../../sources/sites/cps4all-github-io.md)
- [具身智能小站 9 篇盘点（2026-08-24）](../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md)
- [arXiv PDF](https://arxiv.org/pdf/2608.19422)：已通读全文正文（§1 Introduction、§2 Topics、§3 Workshop Plan、§4–§6）；参考文献表略读

## 推荐继续阅读

- [arXiv:2608.19422](https://arxiv.org/abs/2608.19422)
- [CPS4All 工作坊站](https://cps4all.github.io/)
