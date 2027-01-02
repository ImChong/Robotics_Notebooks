---
type: entity
tags: [paper, vla, manipulation, agent, long-horizon]
status: complete
updated: 2027-01-02
arxiv: "2609.29204"
code: https://github.com/Haaareally/AdaHVLA-Adaptive_Harness_VLA
related:
  - ../overview/embodied-research-12-papers-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-167.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-167.md
  - ../../sources/papers/adahvla_arxiv_2609_29204.md
  - ../../sources/repos/adahvla.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md
summary: "AdaHVLA（arXiv:2609.29204）：长程 VLA 的显式 harness（记忆/阶段/恢复/完成判断）可据执行证据修订；Haaareally/AdaHVLA 已开源。"
authors:
  - "Junyi Tang"
  - "Jie Peng"
  - "Zezhen Ding"
  - "Yuan Shen"
  - "Tianlong Chen"
institutions: [hkust, cuhk]
---

# AdaHVLA

**AdaHVLA**（*Adaptive Harnesses for Long-Horizon Vision-Language-Action Execution*，[arXiv:2609.29204](https://arxiv.org/abs/2609.29204)，[代码](https://github.com/Haaareally/AdaHVLA-Adaptive_Harness_VLA)）收录自 [具身智能小站 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)。

> 署名核对（2027-01-02）：[arXiv:2609.29204v1 作者元数据](https://arxiv.org/abs/2609.29204v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.29204v1) 中明确匹配的已注册机构：HKUST、CUHK。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**长程 VLA 把记忆、阶段推进、恢复与完成检查写成可修改 harness，而不是只靠单次 forward 硬撑全任务。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| IL | Imitation Learning | 模仿学习 |
| SR | Success Rate | 任务成功率 |
| WM | World Model | 世界模型 |

## 为什么重要

- 纳入 [12 篇具身研究清单](../../wiki/overview/embodied-research-12-papers-technology-map.md) 主线，与同期 VLA / 接触 / 规划 / 安全论文可横向对照。
- 公众号强调的可操作读法：先看 **任务信息需求**（如 PolyUMI 旋灯泡仍以视觉最优）与 **评测口径**（如 Self-Adaptive 多 trial、BeyondRetarget 仿真片段非真机 SR）。
- 开源状态（步骤 2.5）：**已开源**。

## 核心原理

持久上下文保留历史和完成状态，VLA 接管局部动作；代码适配的是执行 harness，而非底层策略网络。

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.29204](https://arxiv.org/abs/2609.29204) |
| **项目页** | 见论文 / 公众号链接 |
| **代码** | https://github.com/Haaareally/AdaHVLA-Adaptive_Harness_VLA |
| **开源** | **已开源** |

## 实验与评测（公众号口径）

- 指标与消融以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md) 与 **原文 PDF** 为准；本页不复制整表。
- 读复现前先核对：样本规模、是否仿真/真机、是否允许多次 attempt。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户
  participant R as 官方仓库
  participant M as 训练/推理入口
  participant E as 仿真或真机
  U->>R: clone + 依赖安装
  U->>M: 配置与权重
  M->>E: rollout / 控制
  E-->>U: 指标日志
```


## 结论

**总判：AdaHVLA 适合作为「长程 VLA 把记忆、阶段推进、恢复与完成检查写成可修改 harness，而不是…」方向的入口页；细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md) 对照选型，避免与同名不同 arXiv 的工作混淆（如 RAPID vs RAPID-VLM-RL）。
2. 开源为 **已开源** 时优先从项目页 Code 区核实，再写复现计划。
3. 长程 / 部署类条目（AdaHVLA、HarnessPAI、Self-Adaptive VLA）同时记录 **成功率定义** 与 **失败恢复预算**。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [Harness VLA](./paper-harness-vla.md) | 冻结 VLA 作可重试原语、由记忆增强 planner 编排；AdaHVLA 进一步让 **harness 本身**（代码式协调策略）据机器人执行证据迭代修订 |
| [HarnessPAI](./paper-harnesspai.md) | 同为「可演化代码 harness」；HarnessPAI 跨 rollout 演化程序并把失败蒸馏成技能库，AdaHVLA 把适配拆成 **证据分析 / harness 修订 / 行为评估** 三个解耦 agent 上下文，并用 **有状态修订图** 保留备选 harness 与适配记忆 |
| [HarnessBank](./paper-harnessbank.md) | 通用 agent 基准上的 harness 自进化 + 门控筛选；AdaHVLA 把自进化落到 **VLA 长程执行**，修订由可检验的协调假设驱动、再用 rollout 验证 |
| [NaVILA](./paper-notebook-navila-legged-robot-vision-language-action-model.md) | 腿式 VLN 的 VLA 基线；摘要报告 AdaHVLA 在 NaVILA-LH 上把平均测试成功率从 **22.5%** 提到最高 **57.5%** |
| [Self-Adaptive VLA](./paper-self-adaptive-vla.md) | 在策略内部（失败 rollout context token）做部署适应；AdaHVLA **不改 VLA 权重**，只改外层 harness，三种 VLA 骨干操作成功率较初始 harness 最多 **+30.8 pp** |

## 工程实践

先冻结执行策略，逐轮单独记录规划/局部动作及纠偏次数。

## 局限与风险

长任务实验不替代任意新操作能力或持续学习的验证。

### 原文核对：证据与适用边界

持久上下文保留历史和完成状态，VLA 接管局部动作；代码适配的是执行 harness，而非底层策略网络。

长任务实验不替代任意新操作能力或持续学习的验证。

## 关联页面

- [具身研究 12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md)
- [Manipulation](../tasks/manipulation.md)
- [VLA](../methods/vla.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-167.md)

- [adahvla 论文归档](../../sources/papers/adahvla_arxiv_2609_29204.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)

## 推荐继续阅读

- [arXiv:2609.29204](https://arxiv.org/abs/2609.29204)
