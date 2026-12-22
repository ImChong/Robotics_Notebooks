---
type: overview
tags: [overview, survey, embodied-ai, open-source, reproducibility, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-gift-intermediate-feature-training.md
  - ../entities/paper-adarobovlg.md
  - ../entities/paper-irwoz-2.md
  - ../entities/paper-network-design-reproducible.md
  - ../entities/paper-minerva-libero.md
  - ../entities/paper-failbench.md
  - ../entities/paper-xr2-bimanual-household.md
  - ../entities/paper-bridge-humanoid.md
  - ../entities/paper-artis-gripper.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
  - ../tasks/humanoid-locomotion.md
  - ./open-source-system-reliability-8-papers-technology-map.md
original:
  - ../../sources/papers/gift_arxiv_2609_04193.md
  - ../../sources/papers/minerva_libero_arxiv_2609_03715.md
  - ../../sources/papers/inbound-next200-087-paper-adarobovlg.md
  - ../../sources/papers/inbound200-20261212-295-paper-xr2-bimanual-household.md
  - ../../sources/papers/next500-20261212-rank-265.md
  - ../../sources/papers/failbench_arxiv_2609_03611.md
  - ../../sources/papers/next500-20261212-rank-289.md
  - ../../sources/papers/bridge_humanoid_arxiv_2609_03497.md
  - ../../sources/papers/artis_gripper_arxiv_2609_03362.md
sources:
  - ../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-09-04.md
  - ../../sources/raw/wechat_embodied_station_9_papers_open_source_2026-09-04.md
summary: "依据具身智能小站 2026-09-04 九篇盘点，把近期工作读成控制相关表征、可泛化抓取、开放数据、容量下限、失败裁判、可复现硬件四块拼图。"
---

# 开源可复现性：9 篇论文的阅读坐标

> **本页定位**：为 [具身智能小站 · 9篇具身智能新论文开源](https://mp.weixin.qq.com/s/IDeWoG3ykIlyPJJcYpPLhg)（2026-09-04）提供 **按四类问题组织的阅读坐标**；不复述每篇方法细节。姊妹盘点见 [开源系统可靠性 8 篇](./open-source-system-reliability-8-papers-technology-map.md)、[接触丰富操作 7 篇](./contact-rich-manipulation-7-papers-technology-map.md)。

## 一句话定义

**这一批开源论文的价值不在又一个模型名，而在把表征、数据、评测与硬件同时变成可复现资产。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| WAM | World Action Model | 联合未来观测与动作 |
| VLM | Vision-Language Model | 失败检测裁判 |
| LIBERO | Lifelong Robot Learning | MINERVA / GIFT 共用操作基准 |

## 为什么重要

能否重建同一次试验，取决于数据切分、模型配置、硬件和评测脚本能否配齐。一个仓库链接只能确认其中一部分。

- 公众号把 9 篇串在「数据 / 代码 / 检查点 / 硬件 / 评测一起开源」叙事里。
- **9 篇各有一页**，可逐篇点开核对数据 / 代码 / 权重的开源边界。
- 把 9 篇放在一页里横向对照，也避免把「有项目页」读成「已可复现」。

## 流程总览

```mermaid
flowchart TB
  subgraph REP["表征与容量"]
    GIFT[GIFT 中间特征]
    MIN[MINERVA 容量下限]
  end
  subgraph POL["操作策略"]
    ADA[AdaRoboVLG 跨手型抓取]
    XR[XR-2 双臂家务]
  end
  subgraph EVAL["数据与评测"]
    IR[IRWOZ 2.0 工业对话]
    FB[FailBench 失败裁判]
  end
  subgraph HW["可复现硬件"]
    ND[Network Design 装配唯一]
    BR[BRIDGE 共设计人形]
    AR[ARTiS 拆解夹爪]
  end
  REP --> SYS[可复现系统能力]
  POL --> SYS
  EVAL --> SYS
  HW --> SYS
```

## 分组索引

### 控制相关表征与容量

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 01 | GIFT | **待发布** | [paper-gift-intermediate-feature-training](../entities/paper-gift-intermediate-feature-training.md) | [2609.04193](../../sources/papers/gift_arxiv_2609_04193.md) |
| 05 | MINERVA | **已开源** `k1000dai/MINERVA` | [paper-minerva-libero](../entities/paper-minerva-libero.md) | [2609.03715](../../sources/papers/minerva_libero_arxiv_2609_03715.md) |

### 可泛化操作与规模数据

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 02 | AdaRoboVLG | **待发布** | [paper-adarobovlg](../entities/paper-adarobovlg.md) | [2609.04096](../../sources/papers/inbound-next200-087-paper-adarobovlg.md) |
| 07 | XR-2 / 双臂家务 | **部分开源**（HF 数据；策略未见） | [paper-xr2-bimanual-household](../entities/paper-xr2-bimanual-household.md) | [2609.03591](../../sources/papers/inbound200-20261212-295-paper-xr2-bimanual-household.md) |

### 对话数据与失败裁判

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 03 | IRWOZ 2.0 | **部分开源**（Dataport + 旧仓） | [paper-irwoz-2](../entities/paper-irwoz-2.md) | [2609.04030](../../sources/papers/next500-20261212-rank-265.md) |
| 06 | FailBench | **部分开源**（站点镜像，harness 未见） | [paper-failbench](../entities/paper-failbench.md) | [2609.03611](../../sources/papers/failbench_arxiv_2609_03611.md) |

### 可复现硬件与装配

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 04 | Network Design | **已开源** `Barabasi-Lab/NetworkDesign` | [paper-network-design-reproducible](../entities/paper-network-design-reproducible.md) | [2609.03852](../../sources/papers/next500-20261212-rank-289.md) |
| 08 | BRIDGE | **部分开源**（`.stp` CAD；控制/BOM 待录用） | [paper-bridge-humanoid](../entities/paper-bridge-humanoid.md) | [2609.03497](../../sources/papers/bridge_humanoid_arxiv_2609_03497.md) |
| 09 | ARTiS | **部分开源**（CAD/BOM；控制未见） | [paper-artis-gripper](../entities/paper-artis-gripper.md) | [2609.03362](../../sources/papers/artis_gripper_arxiv_2609_03362.md) |

## 读法建议

1. **做 VLA 表征** — 从 [GIFT](../entities/paper-gift-intermediate-feature-training.md) 入手，对照 [WAM](../concepts/world-action-models.md)。
2. **读 LIBERO 分数** — 先看 [MINERVA](../entities/paper-minerva-libero.md) 的容量下限与 Plus 掉点。
3. **做跨手型抓取** — [AdaRoboVLG](../entities/paper-adarobovlg.md) + [抓取选型](../queries/grasp-policy-selection.md)。
4. **做家务双臂** — [XR-2](../entities/paper-xr2-bimanual-household.md) 先下数据，再等策略仓。
5. **做评测治理** — [FailBench](../entities/paper-failbench.md) 管视觉裁判；[IRWOZ 2.0](../entities/paper-irwoz-2.md) 管工业听懂。
6. **做开放硬件** — [BRIDGE](../entities/paper-bridge-humanoid.md) 看共设计，[ARTiS](../entities/paper-artis-gripper.md) 看末端，[Network Design](../entities/paper-network-design-reproducible.md) 看装配是否唯一。

## 工程实践

从 AdaRoboVLG 表 I 选定同一只 DH3 手，分别复核 Dense 和 Loose 两种场景。前者为 90.3% 对 91.2%，后者为 88.6% 对 78.2%。先固定抓取器和场景密度，再选择复现基线。

## 局限与边界

不同密度下方法排序会反转。部位识别与抓型分类又用了另一套协议。索引中的开放状态记录收录时可见的材料，实际复现还需逐项确认权重和数据许可。

## 关联页面

- [VLA](../methods/vla.md)
- [World Action Models](../concepts/world-action-models.md)
- [Manipulation](../tasks/manipulation.md)
- [Humanoid Locomotion](../tasks/humanoid-locomotion.md)
- [开源系统可靠性 8 篇](./open-source-system-reliability-8-papers-technology-map.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [具身智能小站 2026-09-04 九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-09-04.md)
- [原始抓取](../../sources/raw/wechat_embodied_station_9_papers_open_source_2026-09-04.md)

## 推荐继续阅读

- [公众号原文](https://mp.weixin.qq.com/s/IDeWoG3ykIlyPJJcYpPLhg)
