---
type: entity
tags: [paper, manipulation, vla, agent, simulation]
status: complete
updated: 2027-01-02
arxiv: "2609.30249"
related:
  - ../overview/embodied-research-12-papers-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original: ../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md
sources:
  - ../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md
summary: "RAPID（arXiv:2609.30249）：从示范推断目标/原语/可交互环境并迭代验证程序；对象关系表征利于迁移；项目页未列代码（入库日）。"
authors:
  - "Yuyao Liu"
  - "Jiayuan Mao"
  - "David Hsu"
  - "Leslie Pack Kaelbling"
  - "Tomás Lozano-Pérez"
institutions: [mit, nus, upenn, nvidia]
---

# RAPID

**RAPID**（*Robot Agentic Programming from Demonstrations*，[arXiv:2609.30249](https://arxiv.org/abs/2609.30249)，[项目页](https://yuyaoliu.me/projects/rapid)）收录自 [具身智能小站 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)。

> 署名核对（2027-01-02）：[arXiv:2609.30249v1 作者元数据](https://arxiv.org/abs/2609.30249v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.30249v1) 中明确匹配的已注册机构：Massachusetts Institute of Technology、National University of Singapore、University of Pennsylvania、NVIDIA。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**一次示范后推断可执行 agent 程序，并在仿真中迭代验证，而不是假设即时学会全部细节。**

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
- 开源状态（步骤 2.5）：**待发布**。

## 流程总览

```mermaid
flowchart TD
    D["单次视觉人类示范 D + 语言描述 l"] --> SEG["分段：子 agent 切成 K 个交互片段 D1..DK"]
    SEG --> REC["Real-to-sim 重建：VLM 识别物体 → SAM 3 分割 → SAM 3D 重建网格 → FoundationPose 配准 → MuJoCo 环境"]
    SEG --> SPEC["推断每段子目标 Gi 与成功判据 Ψi"]
    REC --> VAR["合成可行场景变体：随机化外观/尺寸/位姿/物理参数 + agent 写过滤器"]
    SPEC --> PROP["coding agent 生成 primitive：关系接口 Ci、几何解析器 ρi、代价 Ji（局部轨迹优化程序，CEM 求解）"]
    VAR --> LOOP["执行-验证-修订循环：在重建环境与变体上跑 Ψi，失败则诊断并修订"]
    PROP --> LOOP
    LOOP --> LIB["验证通过的 primitive 冻结入库 P"]
    LIB --> STRAT["推断整体目标 GΠ 与 ΨΠ；用角色映射 mk 与连接约束 ck 组合 primitive 为 strategy Π"]
    STRAT --> LOOP2["同样的验证-修订循环：primitive 固定，只改组合"]
    LOOP2 --> FROZEN["冻结的 strategy Π"]
    FROZEN --> DEP["部署：新场景 RGB-D + 指令 → 重建仿真 → 轻量语义绑定 → 实例化 Π → 轨迹优化 → 机器人执行"]
```

图依据：论文 §III（Strategy Construction/Deployment）、§IV、§V / Fig.2、Algorithm 1

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.30249](https://arxiv.org/abs/2609.30249) |
| **项目页** | https://yuyaoliu.me/projects/rapid |
| **代码** | 截至入库日未列 |
| **开源** | **待发布** |

## 实验与评测（含历史二手线索）

- 指标与消融以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md) 与 **原文 PDF** 为准；本页不复制整表。
- 读复现前先核对：样本规模、是否仿真/真机、是否允许多次 attempt。

## 源码运行时序图

**不适用**（截至 2026-09-26 项目页未提供可运行官方代码仓库；见 [sources/papers/rapid-agentic-programming_arxiv_2609_30249.md](../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md)）。

## 结论

**总判：RAPID 适合作为「一次示范后推断可执行 agent 程序，并在仿真中迭代验证，而不是假设即时学会全…」方向的入口页；细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md) 对照选型，避免与同名不同 arXiv 的工作混淆（如 RAPID vs RAPID-VLM-RL）。
2. 开源为 **待发布** 时优先从项目页 Code 区核实，再写复现计划。
3. 长程 / 部署类条目（AdaHVLA、HarnessPAI、Self-Adaptive VLA）同时记录 **成功率定义** 与 **失败恢复预算**。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [RAPID（VLM-RL）](./paper-rapid-vlm-rl.md) | **同名不同 arXiv**：那篇是 VLM 偏好奖励 + GPU 并行 RL 的训练加速，与本文无关 |
| Code-as-Policies 类代码策略 | 通常需人工给出任务规格、动作原语与验证环境；RAPID 从 **单次视觉人类示范** 自动推断三者，再由编码 agent 生成—验证—修订程序 |
| [HarnessPAI](./paper-harnesspai.md) | 演化代码 harness 去组织已有动作模型；RAPID 的原语本身是 **轨迹优化程序**，用对象级关系约束组合，面向接触丰富的非抓取操作 |
| [Code-as-World](./paper-code-as-world.md) | 用可执行代码表示 **物理世界** 做推理；RAPID 用代码表示 **策略**，强调对象中心关系表示以泛化到物体位姿/形状/材质与环境变化 |
| [LIBERO](./libero-benchmark.md) | 抓取类任务在 LIBERO-Pro 上评测；八个非抓取任务另在 Franka 真机全部部署 |

## 工程实践

把每个优化原语配上对象关系和可执行成功谓词，留出新位置与新任务布局评估，不只查看生成代码是否能启动。

## 局限与风险

接触丰富实验以模拟为主，真机有限且未证明可泛化到灵巧手。

### 原文评测口径

表 III LIBERO-Pro 不使用示范，RAPID 仅接收文字及 1 个调试场景，ASPIRE 使用每任务 15 个；libero-spatial 的任务扰动为 0.81 对 0.60，不能用来证明单示范模块的净收益。

## 关联页面

- [具身研究 12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md)
- [Manipulation](../tasks/manipulation.md)
- [VLA](../methods/vla.md)

## 参考来源

- [rapid-agentic-programming 论文归档](../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.30249)：已通读方法部分（实验与附录以略读为准）：§III 概述、§IV 对象中心关系程序、§V 示范驱动的 agentic 编程（含 Algorithm 1）

## 推荐继续阅读

- [arXiv:2609.30249](https://arxiv.org/abs/2609.30249)
- [项目页](https://yuyaoliu.me/projects/rapid)
