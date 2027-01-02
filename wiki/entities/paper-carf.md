---
type: entity
tags:
  - paper
  - imitation-learning
  - flow-matching
  - manipulation
  - failure-data
status: complete
updated: 2027-01-02
arxiv: "2609.21982"
related:
  - ../overview/contact-rich-sim-10-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-176.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-176.md
  - ../../sources/papers/carf_arxiv_2609_21982.md
  - ../../sources/sites/carf.md
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "CARF（arXiv:2609.21982）：progress scorer 区分推进片段与失败关键段，flow matching 对前者吸引、对后者排斥；仿真与真机均优于 success-only/all-data IL。"
authors:
  - "Shuqi Zhao"
  - "Bang Du"
  - "Cheng-En Wu"
  - "Yichen Xie"
  - "Yixiao Wang"
  - "Masayoshi Tomizuka"
---

# CARF（arXiv:2609.21982）

**CARF**（*CARF: Contrastive Attraction-Repulsion of Failure-Guided Flow Matching*，[arXiv:2609.21982](https://arxiv.org/abs/2609.21982)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)（策展档位：**扫读**）。

> 署名核对（2027-01-02）：[arXiv:2609.21982v1 作者元数据](https://arxiv.org/abs/2609.21982v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**progress scorer 区分推进片段与失败关键段，flow matching 对前者吸引、对后者排斥；仿真与真机均优于 success-only/all-data IL。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习 |
| SR | Success Rate | 任务成功率 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |
| WAM | World-Action Model | 联合未来观测与动作的策略 |

## 为什么重要

- 公众号将本文归入「接触丰富操作为何总在仿真里失真」专题；扫读档位。
- **加州大学伯克利分校**；开源结论：**待发布**（步骤 2.5，2026-09-21）。
- 失败轨迹含异质片段，粗粒度丢弃或全量模仿都浪费；CARF 显式分离有用与有害段。

## 流程总览

```mermaid
flowchart TD
    A["成功示教轨迹"] --> B["按夹爪状态变化切分 K 个子任务"]
    B --> C["指数式 progress 标签"]
    A --> D["随机扰动夹爪状态生成合成失败"]
    C --> E["训练 Progress Prediction Scorer（三层 MLP）"]
    D --> E
    E --> F["冻结 scorer"]
    F --> G["真实失败轨迹 → chunk 重要性分数 g = p_末 − p_首"]
    G --> H{"按阈值 τ1/τ2 划分"}
    H -->|"g ≥ τ1"| I["Progressive Segments"]
    H -->|"g ≤ τ2"| J["Failure-Critical Segments"]
    H -->|"中间"| K["Indeterminate Segments（丢弃）"]
    L["成功数据 L_suc"] --> M["Flow Matching 策略训练"]
    I -->|"吸引 L_suc|fail"| M
    J -->|"排斥：ReLU 边界项"| M
    M --> N["推理：scorer 不参与"]
```

图依据：论文 §III-A / §III-B / §III-C、Fig. 2。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.21982](https://arxiv.org/abs/2609.21982) |
| **开源** | **待发布** |
| **策展摘要** | progress scorer 区分推进片段与失败关键段，flow matching 对前者吸引、对后者排斥；仿真与真机均优于 success-only/all-data IL。 |

## 源码运行时序图

**不适用**（截至 2026-09-21 项目页/arXiv 未发布可运行官方代码，或仓库尚无可辨识训练/推理入口）。

## 实验与评测

- 定量指标与 baseline 协议以 arXiv PDF 与项目页为准；本页为清单级摘要。
- 读法：先确认任务设定（仿真/真机、传感器、成功定义）再对比 headline 数字。

## 与其他工作对比

> 本页为清单级摘要，下表只做**定位对照**；数字未与下列各页核对同一评测协议，不可横比。

| 对照 | 差异读法 |
|------|----------|
| [RAPID](./paper-rapid-vlm-rl.md) | 同专辑 **深读** 档：并行仿真 + VLM 奖励管线，关注训练吞吐与 API 成本 |
| [CRISP](./paper-crisp.md) | 同专辑 **跟进** 档：接触仿真几何与求解器，关注 peg-in-hole/装配物理准确性 |
| [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md) | 同批次横向对照入口：本文列 **扫读** 档位 |

## 结论

**CARF 代表「扫读」档位的 imitation-learning 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**待发布**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [RAPID](./paper-rapid-vlm-rl.md) / [GALA](./paper-gala.md) / [CRISP](./paper-crisp.md) 形成「并行奖励 → 跨形态表征 → 接触仿真」阅读链。
3. 若做工程选型，先对齐传感器栈、仿真器与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 工程实践

保留失败标注来源与轨迹内状态，对照不同权重时固定成功示范和评测预算。

## 局限与风险

标注失败不能证明其中每个动作错误；结果只覆盖受测任务和收集方式。

### 原文核对：证据与适用边界

§III 区分失败轨迹内关键误动作与其他过渡，利用过渡重要度决定对比信号，不把整段失败示范一律推远。

标注失败不能证明其中每个动作错误；结果只覆盖受测任务和收集方式。

## 关联页面

- [contact-rich-sim-10-papers-technology-map](../overview/contact-rich-sim-10-papers-technology-map.md)
- [sim2real](../concepts/sim2real.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-176.md)

- [carf_arxiv_2609_21982.md](../../sources/papers/carf_arxiv_2609_21982.md)
- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)
- [arXiv:2609.21982](https://arxiv.org/abs/2609.21982)
- [arXiv PDF](https://arxiv.org/pdf/2609.21982)：已通读方法部分（实验与附录以略读为准）：§III-A/B/C 方法、§IV-A 实验设定与实现细节

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.21982)
- [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md)
