---
type: entity
tags:
  - paper
  - active-perception
  - manipulation
  - vla
status: complete
updated: 2027-01-02
arxiv: "2609.20615"
code: https://github.com/Kratos-Wen/INSPECT
related:
  - ../methods/vla.md
  - ./paper-activescale.md
  - ../tasks/manipulation.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../overview/contact-wm-10-papers-technology-map.md
sources:
  - ../../sources/papers/inspect_arxiv_2609_20615_fulltext_audit_20261212.md
  - ../../sources/papers/inspect_arxiv_2609_20615.md
  - ../../sources/repos/inspect.md
  - ../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md
summary: "INSPECT（arXiv:2609.20615）：从智能眼镜助手问答/证据确认蒸馏机器人选视角监督；PI-TwinSwap + claim-indexed supervision；测试时不看候选图像。"
original:
  - ../../sources/papers/inspect_arxiv_2609_20615_fulltext_audit_20261212.md
authors:
  - "Di Wen"
  - "Kailun Yang"
  - "Wenhao Guo"
  - "Yitian Shi"
  - "Junwei Zheng"
  - "Yufan Chen"
  - "Ruiping Liu"
  - "Jiale Wei"
  - "Rania Rayyes"
  - "Kunyu Peng"
institutions: [kit, hunan]
---

# INSPECT（arXiv:2609.20615）

**INSPECT**（*Learning Robot View Selection from Assistant Use*，[arXiv:2609.20615](https://arxiv.org/abs/2609.20615)，[代码](https://github.com/Kratos-Wen/INSPECT)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md)（策展档位：**跟进**）。

> 署名核对（2027-01-02）：[arXiv:2609.20615v1 作者元数据](https://arxiv.org/abs/2609.20615v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.20615v1) 中明确匹配的已注册机构：Karlsruhe Institute of Technology、Hunan University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**从智能眼镜助手问答/证据确认蒸馏机器人选视角监督；PI-TwinSwap + claim-indexed supervision；测试时不看候选图像。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World-Action Model | 联合预测未来观测与动作的策略 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| SR | Success Rate | 任务成功率 |
| IL | Imitation Learning | 模仿学习 |
| GS | Gaussian Splatting | 高斯溅射三维表示 |

## 为什么重要

- 公众号将本文归入「接触时视觉之外还需预测什么」专题；跟进档位。
- **（待论文正式披露）**；开源结论：**已开源**（步骤 2.5，2026-09-18）。
- 与 tactile/WAM、主动视角、多智能体场景理解、Sim2Real、人形导航等主线交叉。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.20615](https://arxiv.org/abs/2609.20615) |
| **开源** | **已开源** |
| **策展摘要** | 从智能眼镜助手问答/证据确认蒸馏机器人选视角监督；PI-TwinSwap + claim-indexed supervision；测试时不看候选图像。 |


## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant CLI as cli.py replay
  participant A as RecordingRobotAdapter
  participant Decision as RobotProceduralDecisionLoop
  participant P as 视角策略
  CLI->>A: 加载录制观测
  CLI->>Decision: 提供证据图和候选视角，再调用 step
  Decision->>A: 读取观测
  Decision->>P: 按证据与成本选择视角
  Decision-->>CLI: 判定与推荐动作
  CLI->>CLI: 写 JSON 与动作日志
```

节点对齐 [`sources/repos/inspect.md`](../../sources/repos/inspect.md) 与 README 入口。

## 实验与评测

- 定量指标与 baseline 协议以 arXiv PDF 与项目页为准；本页为清单级摘要。
- 读法：先确认任务设定（仿真/真机、传感器、成功定义）再对比 SR/延迟/路径长度等 headline 数字。

## 与其他工作对比

> 本页为清单级摘要，下表只做**定位对照**：本文数字未与下列各页核对同一评测协议，不可横比。

| 对照 | 差异读法 |
|------|----------|
| [ActiveScale](./paper-activescale.md) | 同为主动感知，**监督接口不同**：ActiveScale 用人类第一视角与机器人示范中训，再任务适配，联合学习相机与操作；INSPECT 借问答/证据确认监督选视角。前者不是仅机器人自身数据 |
| [CoRef-GS](./paper-coref-gs.md) | 同批次里「视野不够」的另一解：CoRef-GS 合并多机器人已有视角，INSPECT 让单体主动去换。动作预算 vs 通信预算 |
| **测试时看遍候选图像的选视角做法**（本文要避开的默认做法） | 同为选视角，差别在**推理时要不要先把候选都看一遍**：INSPECT 用 claim-indexed 监督把选择能力训进模型，测试时不看候选图像，省的是候选渲染/拍摄的那一轮开销 |
| [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) | 该页给感知栈分层；INSPECT 落在「视角选择」这一层，上游标定与分割质量不由它负责 |
| [10 篇技术地图](../overview/contact-wm-10-papers-technology-map.md) | 同批次横向对照入口：本文列 **跟进** 档位 |

## 结论

**INSPECT 代表「跟进」档位的 active-perception 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**已开源**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [Agile-WAM](./paper-agile-wam.md) / [INSPECT](./paper-inspect-view-selection.md) 等形成「触觉 WAM → 主动视角 → 系统平台」阅读链。
3. 若做工程选型，先对齐传感器栈与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 关联页面

- [vla](../methods/vla.md)
- ./paper-activescale.md
- [manipulation](../tasks/manipulation.md)
- [robot-perception-stack-selection-loop](../queries/robot-perception-stack-selection-loop.md)
- [10 篇技术地图](../overview/contact-wm-10-papers-technology-map.md)

## 工程实践

将视角可判定性和机械臂实际移动分开评估。原文 Table I 预先隐藏候选视角图像；INSPECT 的 utility 1.205 与 Verifiable@1 0.417 是同一 132 个匹配试验下的结果。可从 [cli.py 离线回放](https://github.com/Kratos-Wen/INSPECT/blob/e5d1a071c46821b8d58ffdb329e315635b42954d/cli.py) 复核该实现：先加载证据图与记录的观测，再由策略对候选视角排序，并导出动作日志及判定。此入口不会驱动真实硬件。

## 局限与风险

候选视角在有界离散格上，132 个试验共享 22 个场景；不能把它们当成 132 次互相独立的实体装配。输出是可观测证据和动作建议，不能保证装配完成或认证安全。

## 参考来源
- [inspect_arxiv_2609_20615.md](../../sources/papers/inspect_arxiv_2609_20615.md)
- [wechat_embodied_station_10_papers_contact_wm_2026-09-18.md](../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md)
- [arXiv:2609.20615](https://arxiv.org/abs/2609.20615)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.20615)
