---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2504.13165"
summary: "RUKA：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_ruka-rethinking-the-design-of-humanoid-hands-wit.md
sources:
  - ../../sources/papers/humanoid_pnb_ruka-rethinking-the-design-of-humanoid-hands-wit.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./ruka-v2-hand.md
authors:
  - "Anya Zorin"
  - "Irmak Guzey"
  - "Billy Yan"
  - "Aadhithya Iyer"
  - "Lisa Kondrich"
  - "Nikhil X. Bhattasali"
  - "Lerrel Pinto"
---

# RUKA

**RUKA: Rethinking the Design of Humanoid Hands with Learning** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2504.13165v1 作者元数据](https://arxiv.org/abs/2504.13165v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RUKA 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在深读笔记写出来之前，这里只保留分类位置与原文入口；方法流程见「流程总览」（依据论文方法部分），结论与指标以论文为准。

## 流程总览

```mermaid
flowchart TD
    G["MANUS 手套经定制 3D 打印件固定在 RUKA 手背<br/>实时给出指尖位置 f_t 与关键点 k_t"]
    G --> D1["自主数据收集 §V-A<br/>在电机限位内均匀采样电机位置并移动手指<br/>再做 100 步随机增减 (拇指重复 500 次，其余手指各 300 次)"]
    D1 --> D2["15 Hz 记录: 指尖位置、关键点、关节角<br/>以及指令电机位置与实际电机位置"]
    D2 --> L["控制器学习 §V-B: 每根手指一个控制器<br/>过去 10 个手指状态 → LSTM 序列编码 → MLP 头 → 预测下一电机位置<br/>(MSE 损失，AdamW)"]
    L --> IO["输入: 拇指用期望指尖位置，其余四指用期望关节角"]
    IO --> RUN["部署: 手套指令 → 控制器 → RUKA 电机位置"]
    CAL["自动标定脚本: 二分搜索各电机在当前肌腱张紧下的最大范围"] -.->|"适配重新组装的手"| RUN
    RUN --> TELE["遥操作 §VI-A: MANUS 手套控手 + ArUco 标记控臂，约 25 Hz"]
    RUN --> POL["策略学习 §VI-B: HuDOR 残差策略微调开环回放<br/>(调整电机位置)"]
```

图依据：论文 §V（Fig.8、Fig.9）、§VI；图仅覆盖控制器学习与应用，硬件设计部分不在图内。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/ruka-rethinking-the-design-of-humanoid-hands-wit` |
| arXiv | <https://arxiv.org/abs/2504.13165> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 RUKA v1 的待读条目：本库真正已 ingest 的内容在后继硬件 RUKA-v2，v1 自身的设计取舍仍待深读笔记补齐。**

- 现阶段可确认的只有策展元数据：分类 12_Hardware_Design、arXiv 2504.13165、深读笔记待撰写。
- 想看具体设计取舍，应先读本库已 ingest 的 [RUKA-v2 Hand](./ruka-v2-hand.md)——它在 v1 基础上增加 2-DoF 腕与指根外展/内收，并全栈开源。
- 保留本页是为了不漏掉 v1 这个前置工作；在笔记完成前不宜把它当作可引用的技术结论来源。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[ruka-v2-hand](./ruka-v2-hand.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 后继硬件（本库已 ingest）：[RUKA-v2 Hand](./ruka-v2-hand.md) — 在 v1 基础上增加 **2-DoF 腕** 与 **指根外展/内收**，全栈开源（[ruka-hand-v2.github.io](https://ruka-hand-v2.github.io/)）
- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [机器人操作](../tasks/manipulation.md)：了解抓取与物体操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械结构、末端与控制接口。

## 参考来源

- [humanoid_pnb_ruka-rethinking-the-design-of-humanoid-hands-wit.md](../../sources/papers/humanoid_pnb_ruka-rethinking-the-design-of-humanoid-hands-wit.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2504.13165>
- [arXiv PDF](https://arxiv.org/pdf/2504.13165)：已通读方法部分（实验与附录以略读为准）：§V 控制器、§VI 应用；§III 硬件设计与 §IV 硬件测试未逐段细读，故图中不含硬件部分

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
