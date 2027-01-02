---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2505.09577"
venue: "arXiv 2025"
summary: "Integrates tactile perception into vision-language foundation model for contact-rich manipulation challenges such as peg-in-hole insertion."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2505_09577_vtla-vision-tactile-language-action-mode.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/papers/sa-2505-09577-vtla-vision-tactile-language-action-model-with-p_arxiv_2505_09577.md
  - ../../sources/sites/vtla-insertion-project.md
original:
  - ../../sources/papers/sa-2505-09577-vtla-vision-tactile-language-action-model-with-p_arxiv_2505_09577.md
authors:
  - "Chaofan Zhang"
  - "Peng Hao"
  - "Xiaoge Cao"
  - "Xiaoshuai Hao"
  - "Shaowei Cui"
  - "Shuo Wang"
institutions: [baai]
---

# VTLA

**VTLA: Vision-Tactile-Language-Action Model with Preference Learning for Insertion Manipulation** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 015/065** 篇，分组 **21 Unified Vision-Tactile-Language-Action Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.09577v1 作者元数据](https://arxiv.org/abs/2505.09577v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2505.09577v1) 中明确匹配的已注册机构：Beijing Academy of Artificial Intelligence。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Integrates tactile perception into vision-language foundation model for contact-rich manipulation challenges such as peg-in-hole insertion.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Integrates tactile perception into vision-language foundation model for contact-rich manipulation challenges such as peg-in-hole insertion.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["Isaac Gym 仿真数据采集：左右触觉图像序列、腕部相机图像、动作标签（28,000 样本）"] --> B["组织为指令格式：触觉在前、视觉在后（视觉引导）"]
    B --> C["触觉图像经 ViT 提取时序触觉 token"]
    B --> D["视觉图像经视觉编码器得视觉 token"]
    B --> E["文本指令分词得文本 token"]
    C --> F["Qwen2-VL 7B（冻结视觉编码器与适配器，仅调语言模型）"]
    D --> F
    E --> F
    F --> G["阶段 1：NTP 损失监督微调，预测动作 [Δx,Δy,Δrz]"]
    G --> H["微调模型对同一训练样本采样多个动作预测"]
    H --> I["按与真值接近程度构造偏好数据：chosen / rejected"]
    I --> J["阶段 2：DPO 偏好学习"]
    J --> K["VTLA 策略：输出插入动作，仿真训练后真机验证"]
```

图依据：论文 §3.1–3.3 / Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 015/065 |
| 分组 | 21 Unified Vision-Tactile-Language-Action Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.09577> |

## 核心机制（归纳）

### 策展导读要点

Integrates tactile perception into vision-language foundation model for contact-rich manipulation challenges such as peg-in-hole insertion.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.09577) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **21 Unified Vision-Tactile-Language-Action Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VTLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Unified Vision-Tactile-Language-Action Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

0.6 mm 方孔的仿真成功率 90% 来自 50 次，实机 95% 来自 20 次。表 4 中 DPO-1k 的域外 GCR 31.4% 高于 DPO-2k 的 31.2%，增加偏好样本量未继续提高该指标。

[2505.09577v1 PDF](https://arxiv.org/pdf/2505.09577v1) 的§§3–5，表 1、4–5。TacFlex 仿真数据融合视觉、触觉和语言；指令微调加入增强时序 token，再用 DPO 校正动作。表 1 的 GCR 与表 5 的实机成功率是两类指标。详见[原文归档](../../sources/papers/sa-2505-09577-vtla-vision-tactile-language-action-model-with-p_arxiv_2505_09577.md)。

## 源码运行时序图

**不适用**。原文及作者项目页公开 TacFlex、VTLA 和插接评测方法及演示，未列可核验的训练或推理发布入口。

> 核对依据（2026-12-08）：<https://arxiv.org/abs/2505.09577v1>、<https://sites.google.com/view/vtla>。

## 工程实践

不同插孔间隙、步数与成功标准要分别报告。评估 DPO 时保留偏好对数量和域内外条件。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/vtla-insertion-project.md)

- [原文归档](../../sources/papers/sa-2505-09577-vtla-vision-tactile-language-action-model-with-p_arxiv_2505_09577.md)
- [`sources/papers/sun_awesome_touch_2505_09577_vtla-vision-tactile-language-action-mode.md`](../../sources/papers/sun_awesome_touch_2505_09577_vtla-vision-tactile-language-action-mode.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2505.09577>
- [arXiv PDF](https://arxiv.org/pdf/2505.09577)：已通读方法部分（实验与附录以略读为准）：§3.1 数据采集、3.2 视觉引导时序增强 token 与指令微调、3.3 偏好学习（含 Fig.3）；§4.1 实验设置与实现细节（略读）

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2505.09577)
