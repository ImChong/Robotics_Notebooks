---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2027-01-02
project_id: aff-affordance2action-task-conditioned-scene-level-affordanc
arxiv: "2606.04172"
venue: "IEEE RA-L / arXiv 2026"
code: https://github.com/arc-l/a2a
project: https://arc-l.github.io/a2a/
original:
  - ../../sources/papers/aff-2606-04172-a2a_arxiv_2606_04172.md
  - ../../sources/repos/arc-l-a2a.md
summary: "Affordance2Action（arXiv:2606.04172）：包含 A2A-AffordGen 自动标注管线、A2A-Bench、9.7 FPS 实时接地模型 A2A-GroundingModel 与显/隐式策略 A2A-Policy（LIBERO-Object 94.4%）；仓库已部分开源（AffordGen 脚本 + 权重）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_affordance2action-task-conditioned-scene-level-affordanc.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-2606-04172-a2a_arxiv_2606_04172.md
  - ../../sources/repos/arc-l-a2a.md
authors:
  - "Litao Liu"
  - "Yifan Han"
  - "Pengfei Yi"
  - "Wenbo Yu"
  - "Hanqing Wang"
  - "Haoran Du"
  - "Enze Yuan"
  - "Zilin Yuan"
  - "Ruiding Feng"
  - "Michael Liu"
  - "Qi Zhang"
  - "Jingjin Yu"
---

# Affordance2Action

**Affordance2Action: Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation**（arXiv 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.04172v2 作者元数据](https://arxiv.org/abs/2606.04172v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Affordance2Action: Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation——在清单中归入 **Action（Architecture: E2E；Affordance Usage: explicit/implicit；Action Subcategory: Integrated policy · Explicit/implicit representation） ｜ Datasets / Benchmarks（Data Modality: image）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 流程总览

```mermaid
flowchart TD
    D["Objects365 等图像<br/>VLM 过滤出以物体为中心的可交互图像"] --> AG
    subgraph AG["A2A-AffordGen 标注流水线（仅用于造数据）"]
        C["点击策略 Qwen3.5-9B + LoRA<br/>模仿 SimpleClick oracle，冻结 SAM3 执行"] --> SAG["SAG：单实例迭代点击细化<br/>三个停止条件"]
        SAG --> MAG["MAG：SAM3 文本提示候选 + Grounding DINO 框<br/>直接接受 / SAG 细化 / SAG 从零开始"]
        MAG --> TR["Qwen3-VL-32B 生成 TRPS 任务推理指令"]
    end
    AG --> H["人工核验"] --> B["A2A-Bench<br/>任务指令 ↔ 一个或多个功能区域"]
    B --> GM["A2A-GroundingModel<br/>冻结 SAM3 + 轻量 adapter + 文本条件视觉 prompt<br/>三阶段：ORPS、TRPS、成对一致性"]
    I["图像 + 任务指令"] --> GM
    GM --> M["功能部件 mask"]
    M --> P1["A2A-Policy 显式：置信度最高区域作彩色叠加"]
    M --> P2["A2A-Policy 隐式：区域内特征池化送入多模态 transformer"]
    P1 --> DH["action-chunking 扩散动作头"]
    P2 --> DH
```

图依据：论文 §3.1 A2A-Bench / A2A-AffordGen、§3.2 A2A-GroundingModel、§3.3 A2A-Policy / Fig.1–3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | arXiv 2026 |
| 方法名（清单标注） | Affordance2Action |
| 分组 1 | Action · Architecture: E2E；Affordance Usage: explicit/implicit；Action Subcategory: Integrated policy · Explicit/implicit representation |
| 分组 2 | Datasets / Benchmarks · Data Modality: image |
| 论文 | <https://arxiv.org/abs/2606.04172> |

## 核心机制（归纳）

Affordance2Action（A2A）围绕杂乱场景下的「一对多、任务条件化部位 affordance 接地」构建四组件闭环：**A2A-AffordGen** 结合 Qwen 点击策略 + SAM3 + Qwen3-VL-32B 批量生成 **A2A-Bench**；**A2A-GroundingModel** 基于冻结 SAM3 叠接轻量适配器实现 9.7 FPS 实时掩码接地；**A2A-Policy** 分别探索显式叠加与隐式特征池化两条路线驱动扩散动作头。

## 评测与指标

- **TRPS 实时任务条件接地（Table 3，640×480）**：A2A-GroundingModel 达到 **55.41 gIoU / 49.52 cIoU / 56.83 P@50**，单帧 **103 ms（9.7 FPS）**，优于 SAM3-LoRA（52.98 gIoU）与 UAD（28.45 gIoU）。
- **操作策略迁移（Conclusion & Table 12–13）**：在冻结接地先验条件下，A2A-Policy（Explicit）将 LIBERO-Object 成功率从 RGB 基线的 **87.8%** 提升至 **94.4%**；真机 4 项任务（每项 10 次）总成功率由 **22/40** 提升至 **26/40**（A2A-Implicit 为 **25/40**）。

## 原文核对

通读 `arXiv:2606.04172v1` 正文 §1–§5、Table 1–3 与 Table 10–13。[原文归档](../../sources/papers/aff-2606-04172-a2a_arxiv_2606_04172.md)

## 源码运行时序图

仓库为 **部分开源**：`A2A-AffordGen` 数据构建、训练与多步点选推理脚本已公开，而 `A2A-GroundingModel` 与 `A2A-Policy` 仅发布权重/说明，完整训练推理集成尚待补充。下图对应已发布的 `A2A-AffordGen` 推理入口：

```mermaid
sequenceDiagram
  autonumber
  actor CLI as infer_affordgen.py
  participant VLM as Qwen VLM (AffordGen ckpt)
  participant SAM3 as SAM3 分割模型
  CLI->>VLM: Step 0 传入原图与目标描述 description
  loop k = 1..max_steps 直至预测 IoU >= stop_iou
    VLM-->>CLI: 输出下一点击坐标 click 与停止评分
    CLI->>SAM3: 以累计点击序列提示分割生成当前 mask
    CLI->>CLI: 将半透明绿色 mask 叠加到原图用于下一步迭代
  end
  CLI-->>CLI: 保存收敛掩码与可视化结果
```

> 核对依据（2026-12-10）：[`arc-l/a2a@32c6346c`](https://github.com/arc-l/a2a/tree/32c6346c847827a3470ed42c355254451e16f97f) · [`README.md`](https://github.com/arc-l/a2a/blob/32c6346c847827a3470ed42c355254451e16f97f/README.md)、[`A2A-AffordGen/inference/infer_affordgen.py`](https://github.com/arc-l/a2a/blob/32c6346c847827a3470ed42c355254451e16f97f/A2A-AffordGen/inference/infer_affordgen.py)。

## 工程实践

- 目前可完整运行的开源部分为 `A2A-AffordGen`（`data_process/` + `inference/infer_affordgen.py`）；`A2A-GroundingModel` 权重与 `LIBERO-Object` 策略 checkpoint 托管在 Rutgers Box。
- 实机与仿真策略均以冻结接地模块输出为条件，工程集成需关注 9.7 FPS 视觉接地与高频动作块执行之间的异步时钟对齐。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 与偏重开集推理但帧率受限的代理框架（如 [A4-Agent](./paper-aff-2512-14442-a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md)）不同，A2A 用 AffordGen 蒸馏出 9.7 FPS 单模型 A2A-GroundingModel 以满足机器人控制实时性。

## 结论

**Affordance2Action 用「代理交互标注引擎（AffordGen）→ 轻量实时接地（GroundingModel）→ 显/隐式扩散策略（Policy）」打通了场景级一对多 affordance 到真机执行的闭环。**

- **数据引擎蒸馏换取实时性**：先用高成本 VLM + SAM3 迭代点击造高质掩码，再蒸馏为 ~10 FPS 轻量接地模型直接服务操作策略。
- **显式叠加与隐式融合均带来真机收益**：在 LIBERO 与真机 4 任务中，冻结接地先验分别带来 +6.6% 与 +10%（22/40→26/40）成功率增益。
- **注意代码部分开源边界**：当前仅 AffordGen 脚本完整公开，复现 GroundingModel 训练与真机策略需等待后续集成发布。

## 局限与风险

1. 截至核对日（2026-12-10）仓库处于部分开源状态，评估集标注以及 GroundingModel / 真机策略完整运行脚本仍待补全。
2. 9.7 FPS 接地速度在高速动态抓取场景仍可能构成延迟瓶颈，需配合动作块（action chunking）缓冲执行。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordance2action-task-conditioned-scene-level-affordanc.md`](../../sources/papers/affordance_awesome_affordance2action-task-conditioned-scene-level-affordanc.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2606.04172>
- [arXiv PDF](https://arxiv.org/pdf/2606.04172)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.3、Fig.1–3

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2606.04172)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2606.04172](https://arxiv.org/abs/2606.04172)。
- **项目或官方发布入口：** [官方代码或发布入口](https://github.com/arc-l/a2a)。
- **清单记录：** `survey_ax_2606_04172`；本次仅补充身份与链接，未重新通读或核验已有结论。
