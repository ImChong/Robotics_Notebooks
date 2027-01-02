---

type: entity
tags: [paper, vln, vln-survey, navigation, embodied-ai, ucas]
status: complete
updated: 2027-01-02
arxiv: "2304.03047"
summary: "连续环境 VLN-CE 下拓扑建图、跨模态规划与底层控制（含避障）三模块串联的端到端框架。"
related:
  - ../overview/vln-10-papers-technology-map.md
  - ../overview/vln-category-02-algorithm-frameworks.md
  - ../tasks/vision-language-navigation.md
  - ../entities/paper-realm-last-3-meter-vln-grounding.md
original:
  - ../../sources/papers/vln_survey_09_etpnav.md
sources:
  - ../../sources/papers/vln_survey_09_etpnav.md
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
  - ../../sources/papers/realm_last_3_meter_vln_arxiv_2607_03792.md
authors:
  - "Dong An"
  - "Hanqing Wang"
  - "Wenguan Wang"
  - "Zun Wang"
  - "Yan Huang"
  - "Keji He"
  - "Liang Wang"
---

# ETPNav

**ETPNav** 收录于 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) **第 09/10** 篇，归类为 **02 算法框架**。

> 署名核对（2027-01-02）：[arXiv:2304.03047v3 作者元数据](https://arxiv.org/abs/2304.03047v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

连续环境 VLN-CE 下拓扑建图、跨模态规划与底层控制（含避障）三模块串联的端到端框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言指令在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 上经典逐步导航指令数据集 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型，NaVid 等路线的骨干 |

## 为什么重要

- 连续环境拓扑规划代表基线，在 R2R-CE、RxR-CE 上报告大幅性能提升。
- **末段精修上游：** [REALM](../entities/paper-realm-last-3-meter-vln-grounding.md)（CoRL 2026）将 ETPNav-ZS/FT 作为四类 plug-and-play 骨干之一，在 REVERIE-AIM（`sxyxs/REVERIE-AIM` MIT 已开源）上 ONS@0.1m 相对无精修基线约 **翻倍**（arXiv:2607.03792）。
- 连续环境 VLN-CE 下拓扑建图、跨模态规划与底层控制（含避障）三模块串联的端到端框架。

## 流程总览

```mermaid
flowchart TD
    I["输入：全景 RGB-D 观测 O_t（12 视角）+ 指令 W"]
    subgraph M["拓扑建图 Topological Mapping"]
        WP["Waypoint Prediction<br/>仅用深度 + 朝向特征的 transformer 预测器，NMS 采样 K 个 waypoint"]
        GU["Graph Update<br/>Waypoint Localization F_L：并入 visited / ghost 节点或新建 ghost 节点"]
        WP --> GU
    end
    subgraph P["跨模态规划 Cross-Modal Planning"]
        TE["Text Encoder"]
        GE["Cross-Modal Graph Encoder<br/>节点编码 + 图感知自注意力 GASA"]
        GS["Long-term Goal Prediction<br/>对节点打分，选 ghost 节点或 stop 节点"]
        DJ["Dijkstra 最短路 → 子目标节点序列 P_t"]
        TE --> GE --> GS --> DJ
    end
    subgraph C["控制 Control"]
        RF["Rotate-then-Forward 控制器 RF<br/>ROTATE 15° + FORWARD 0.25m"]
        TR["Tryout：检测 FORWARD 后位置不变则尝试预设朝向脱困"]
        RF --- TR
    end
    I --> WP
    I --> TE
    GU -->|"拓扑图 G_t"| GE
    DJ --> RF
    RF -->|"到达子目标后进入下一决策循环"| I
```

图依据：论文 §3 概述（Fig. 1）、§3.1（Fig. 2）、§3.2（Fig. 3）、§3.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 09/10 |
| 分组 | 02 算法框架 |
| 出处 | IEEE TPAMI 2024 · arXiv:2304.03047 |
| 机构 | 中国科学院大学 |

## 核心机制（归纳）

### 1）策展导读要点

**任务形式：** 连续环境 VLN-CE 下拓扑建图、跨模态规划与底层控制（含避障）三模块串联的端到端框架。

### 2）策展导读要点

**机构/出处：** 中国科学院大学 · IEEE TPAMI 2024

### 3）策展导读要点

**在 VLN 地图中的位置：** 02 算法框架（#09/10）。

## 结论

**ETPNav 在连续环境里选择「拓扑建图 → 跨模态规划 → 底层控制（含避障）」三段串联，而不是端到端像素到动作，这让它成为 VLN-CE 里可被反复复用的规划骨干。**

- 起作用的是 **拓扑抽象**：把连续空间压成可规划的图结构，跨模态规划在图上决策，底层控制负责避障执行；R2R-CE、RxR-CE 上报告大幅提升。
- 「可复用骨干」有外部证据：[REALM](../entities/paper-realm-last-3-meter-vln-grounding.md) 把 ETPNav-ZS/FT 当作四类 plug-and-play 骨干之一，在 REVERIE-AIM 上 ONS@0.1m 相对无精修基线约 **翻倍**。
- 这同时划出了边界：ETPNav 强在 **把机器人带到目标区域**，最后米级以内的精确 grounding 需要 REALM 这类下游精修补齐。
- 通用注意事项：连续环境 (VLN-CE) 与离散图设定不可直接混比，benchmark 提升不等于真机部署。

## 工程实践

### 源码运行时序图

对应官方仓库 [`MarSaKi/ETPNav@160e65f`](https://github.com/MarSaKi/ETPNav/tree/160e65f)（统一入口 `run.py`、`vlnce_baselines/ss_trainer_ETP.py`、拓扑策略 `Policy_ViewSelection_ETP.py` 及航点预测器 `waypoint_pred/TRM_net.py`）。以下按 `--run-type train|eval|inference` 展示连续环境拓扑规划闭环：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "run.py (--run-type train|eval|inference)"
    participant Sim as "habitat_extensions (Habitat-Sim VLN-CE)"
    participant WP as "waypoint_pred/TRM_net.py (航点预测器)"
    participant Pol as "models/Policy_ViewSelection_ETP.py"
    participant Trainer as "ss_trainer_ETP.py"

    CLI->>Trainer: 读取 exp-config 并通过 baseline_registry 创建 ETPNav 训练/评估器
    loop 连续环境一步
        Sim-->>WP: 输入全景 RGB-D 观测预测可行局域航点分布
        WP-->>Pol: 将新航点并入演化拓扑图 (graph_utils.py)
        Pol->>Sim: 跨模态 Transformer 选择目标航点，经低层控制器/试错避障导航前行
    end
```

## 常见误区与局限

1. VLN benchmark 提升不等于真机部署；连续环境 (VLN-CE) 与离散图设定不可直接混比。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

- **对比连续环境端到端像素-动作策略与离散图拓扑基线**：ETPNav 将连续环境 VLN-CE 拆解为「拓扑建图 → 跨模态规划 → 底层避障控制」三段串联架构，在 R2R-CE 与 RxR-CE 上报告大幅性能提升，成为 VLN-CE 常用规划骨干（连续环境与离散图设定不可直接混比）。

## 关联页面与关系

- 技术地图：[vln-10-papers-technology-map.md](../overview/vln-10-papers-technology-map.md)
- 分类 hub：[vln-category-02-algorithm-frameworks.md](../overview/vln-category-02-algorithm-frameworks.md)
- 任务页：[vision-language-navigation.md](../tasks/vision-language-navigation.md)
- 末段精修：[REALM](../entities/paper-realm-last-3-meter-vln-grounding.md) — ETPNav 为 REALM 主要上游骨干
- 原始 source：[vln_survey_09_etpnav.md](../../sources/papers/vln_survey_09_etpnav.md)

## 参考来源

- [vln_survey_09_etpnav.md](../../sources/papers/vln_survey_09_etpnav.md) — VLN 10 篇策展摘录
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- 论文：<https://arxiv.org/abs/2304.03047>
- [arXiv PDF](https://arxiv.org/pdf/2304.03047)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1 Topological Mapping、§3.2 Cross-Modal Planning、§3.3 Control、§3.4 Training and Inference）

## 推荐继续阅读

- [VLN 10 篇技术地图](../overview/vln-10-papers-technology-map.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
