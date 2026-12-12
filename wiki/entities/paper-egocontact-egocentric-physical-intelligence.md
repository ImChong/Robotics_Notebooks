---
type: entity
tags:
  - paper
  - cross-embodiment
  - manipulation
status: complete
updated: 2026-12-12
arxiv: "2610.39167"
project_id: egocontact-egocentric-physical-intelligence
related:
  - ../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original:
  - ../../sources/papers/egocontact-egocentric-physical-intelligence_arxiv_2610_39167.md
sources:
  - ../../sources/papers/egocontact-egocentric-physical-intelligence_arxiv_2610_39167.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
summary: "EgoContact：利用第一视角视频评估物理智能（arXiv:2610.39167）：构建包含 22,500 个人工验证交互事件的数据集，提供接触前观测、操作意图和像素级接触位置。将 EgoContact 作为可供性迁移策略的记忆库后，真实机器人抓取成功率从 **16% 提升至 58%"
---

# EgoContact：利用第一视角视频评估物理智能

**EgoContact**（*EgoContact: Evaluating Physical Intelligence with Egocentric Video*，[arXiv:2610.39167](https://arxiv.org/abs/2610.39167)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（Manipulation）。本页对照 arXiv v1 正文核对数据构建、评测和机器人实验；周报仅用于追踪收录来源。

## 一句话定义

**EgoContact：利用第一视角视频评估物理智能——构建包含 22,500 个人工验证交互事件的数据集，提供接触前观测、操作意图和像素级接触位置。将 EgoContact 作为可供性迁移策略的记忆库后，真实机器人抓取成功率从 **16% 提升至 58%**。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |
| IL | Imitation Learning | 模仿学习 |

## 为什么重要

- 周报所述待解决的问题：人类第一视角视频被广泛用于机器人预训练，但模型是否真正理解物体应该在哪里接触，缺少直接评测。

## 流程总览

```mermaid
flowchart TD
    A["Ego4D 第一视角视频<br/>37 个 manipulation-heavy 场景"] --> B["8,626 个候选 clip"]
    B --> C["VISOR-HOS 自动检测候选交互时间点<br/>47,135 个候选事件"]
    C --> D["标注员 verify / adjust / annotate"]
    D --> E1["时间标注<br/>初始接触帧 fc + 观测窗口 [fp_first, fp_last]"]
    D --> E2["空间标注<br/>fc 处拇指与对侧 virtual finger 两个接触点<br/>迁移到 fp_last + 目标物体 bounding box"]
    D --> E3["语义标注<br/>自然语言描述 → Qwen3-VL 归一化为 verb-noun<br/>映射到 Ego4D taxonomy"]
    E1 --> F["EgoContact：22,523 个已验证交互事件"]
    E2 --> F
    E3 --> F
    F --> G["RQ1 未来接触点预测<br/>输入：接触前观测 I + 查询 q → 输出：排序候选点"]
    G --> H["评测对象：affordance grounding / affordance transfer / VLM<br/>指标：PiB · mDST · PCK@1% · PCK@5%（Top-1 / Top-5）"]
    F --> I["RQ2 下游抓取<br/>用 EgoContact 替换 RAM 的 memory bank，策略其余部分不变"]
    I --> J["RAM 检索并迁移接触点 → 投影到物体点云<br/>→ 选最近的 grasp 提案 → 仿真 / 真机评测"]
```

图依据：数据采集与标注流程 + 评测协议图（论文 §III Dataset A–C、§IV-A 任务设定与指标、§IV-B RQ2、Fig. 1、Fig. 3）

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.39167](https://arxiv.org/abs/2610.39167) · [PDF](https://arxiv.org/pdf/2610.39167) |
| **作者（arXiv）** | Deryło, Adam, Gavryushin, Alexey, Cremers, Daniel, Pollefeys, Marc, Wang, Xi |
| **机构（周报所述，未逐条核实）** | 慕尼黑工业大学、苏黎世联邦理工学院、剑桥大学等。 |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02） |
| **周报所述创新点** | 构建包含 22,500 个人工验证交互事件的数据集，提供接触前观测、操作意图和像素级接触位置。将 EgoContact 作为可供性迁移策略的记忆库后，真实机器人抓取成功率从 **16% 提升至 58%**。 |

### arXiv 摘要节选（英文原文）

> Egocentric video has emerged as one of the most scalable sources of data for learning generalizable manipulation priors. Yet, despite its growing use in pretraining robotic policies, it has been underutilized as a validation tool for physical intelligence, a key component of which is understanding where to make contact with an object to achieve an intended interaction.

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

- 周报与摘要给出的数字/场景已写入上表「创新点」与摘要节选；其余实验细节、基线与成功率定义请回到论文正文。
- 读法：先对齐任务设定、传感器与成功定义（仿真/真机），再解读 headline 数字，勿跨论文直接比较。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [Manipulation周报技术地图](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 工程实践

分开评测接触位置、操作意图与真实机器人执行。真实抓取中的记忆检索改进是特定策略与任务的结果，记录分母和目标类别，不视为接触定位精度。

## 局限与风险

原始第一人称视频未直接提供机器人动作与接触力；从像素投影到机器人动作仍需要下游模块。

## 结论

**EgoContact：利用第一视角视频评估物理智能。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 关联页面

- [senlanke-weekly-2026-10-26-30-manipulation-technology-map](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [egocontact-egocentric-physical-intelligence_arxiv_2610_39167.md](../../sources/papers/egocontact-egocentric-physical-intelligence_arxiv_2610_39167.md)
- [wechat_senlanke_weekly_manipulation_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
- [arXiv:2610.39167](https://arxiv.org/abs/2610.39167)
- [arXiv PDF](https://arxiv.org/pdf/2610.39167)：已通读 Abstract、§I–§V（Dataset 的数据整理 / 标注、§IV 实验设定与评测协议、Fig. 1 / Fig. 3）；结果数字与附录以略读为准

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.39167)
