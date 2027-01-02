---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2507.17294"
venue: "arXiv 2025"
summary: "Enhances VLA with tactile sensing without fine-tuning the base VLA; leverages pretrained tactile-language model for semantic feedback and diffusion-based controller for action refinement."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2507_17294_vla-touch-enhancing-vision-language-acti.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/papers/sa-2507-17294-vla-touch-enhancing-vision-language-action-model_arxiv_2507_17294.md
  - ../../sources/repos/jxbi1010-vla-touch.md
original:
  - ../../sources/papers/sa-2507-17294-vla-touch-enhancing-vision-language-action-model_arxiv_2507_17294.md
authors:
  - "Jianxin Bi"
  - "Kevin Yuchen Ma"
  - "Ce Hao"
  - "Mike Zheng Shou"
  - "Harold Soh"
institutions: [nus]
---

# VLA-Touch

**VLA-Touch: Enhancing Vision-Language-Action Models with Dual-Level Tactile Feedback** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 014/065** 篇，分组 **21 Unified Vision-Tactile-Language-Action Frameworks**。

> 署名核对（2027-01-02）：[arXiv:2507.17294v2 作者元数据](https://arxiv.org/abs/2507.17294v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2507.17294v2) 中明确匹配的已注册机构：National University of Singapore。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Enhances VLA with tactile sensing without fine-tuning the base VLA; leverages pretrained tactile-language model for semantic feedback and diffusion-based controller for action refinement.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Enhances VLA with tactile sensing without fine-tuning the base VLA; leverages pretrained tactile-language model for semantic feedback and diffusion-based controller for action refinement.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    G["任务目标 g + 场景图像 o_t"] --> PL["VLM 任务规划器（GPT-4o）<br/>输出单句原子操作指令 I_k"]
    PL --> VLA["基础 VLA（RDT）<br/>按视觉观察 s_t 与指令 I_k 生成动作块 a_t:t+Ta"]
    VLA --> SEG["滑动窗口：每次取未重叠的 T_r 步 a_t:t+Tr"]
    OBS["当前观察：RGB + 本体状态 s_t<br/>触觉力信号 m_t = (X, Y, M)<br/>由 marker tracking 估计"] --> REF
    SEG --> REF["触觉增强控制器 π_I（BRIDGeR 插值扩散）<br/>以 VLA 动作为源分布，输出精修动作"]
    REF --> EXE["执行精修动作并更新观察"]
    EXE --> MORE{"动作块是否已全部精修？"}
    MORE -- 否 --> SEG
    MORE -- 是 --> DONE{"指令 I_k 完成或达最大步数？<br/>（执行失败则退出触发重规划）"}
    DONE -- 否 --> VLA
    DONE -- 是 --> TAC["采集原始触觉输入 o^m_t<br/>（GelSight，6 帧序列）"]
    TAC --> OCT["触觉语言模型 Octopi<br/>转为粗糙度 / 硬度等语言描述 L^m_t"]
    OCT --> PL
```

图依据：论文 §3.1–§3.2 / Fig.1、Algorithm 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 014/065 |
| 分组 | 21 Unified Vision-Tactile-Language-Action Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.17294> |

## 核心机制（归纳）

高层模块将触觉语义转为提示，低层扩散控制器利用力与视觉给基础策略的动作加残差。

## 评测与指标

表 2 的端到端擦拭为 12/20，只保留规划或只保留控制触觉均为 5/20。附录 B 的芒果硬度例中，连续分类值为 75%，离散描述为 60%。附录 C 记录了 RDT 用无触觉动作数据适配，专门的触觉数据用于插值控制器。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-touch-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

擦拭实验显示两级触觉反馈共同提高完成率。

- 将规划触觉和控制触觉分别纳入消融。
- 标注 RDT 适配数据中没有触觉监督。
- 以公开脚本的轨迹误差验证控制残差，再核对实机成功次数。

## 原文核对

通读正文第 1–6 节、算法 1、表 1–2 与附录 A–C。

[论文 PDF](https://arxiv.org/pdf/2507.17294v2) · [原文归档](../../sources/papers/sa-2507-17294-vla-touch-enhancing-vision-language-action-model_arxiv_2507_17294.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as bridge_test.py
  participant D as ControllerDataModule
  participant B as Bridge controller
  participant R as 轨迹误差与可视化
  S->>D: 加载验证集并抽取样本
  S->>B: 载入检查点并启用 eval
  S->>B: predict 输入状态、VLA 先验、图像和力
  B->>S: 返回修正后的动作序列
  S->>R: 对专家动作计算两组 MSE 并输出图
```

发布的离线残差控制评估分别统计原始 VLA 动作与修正动作对专家轨迹的 MSE，可独立检查低层修正。

> 核对依据（2026-12-09）：[`jxbi1010/VLA-Touch@c9f97036`](https://github.com/jxbi1010/VLA-Touch/tree/c9f970366387fc23f1d64a48a7827d3263410d89) · [`README.md`](https://github.com/jxbi1010/VLA-Touch/blob/c9f970366387fc23f1d64a48a7827d3263410d89/README.md)、[`VLA/residual_controller/bridge_test.py`](https://github.com/jxbi1010/VLA-Touch/blob/c9f970366387fc23f1d64a48a7827d3263410d89/VLA/residual_controller/bridge_test.py)、[`VLA/residual_controller/bridge_train.py`](https://github.com/jxbi1010/VLA-Touch/blob/c9f970366387fc23f1d64a48a7827d3263410d89/VLA/residual_controller/bridge_train.py)。

## 工程实践

独立记录高层接触属性判断、低层成功率和反馈频率。现有插值控制上限约 8 Hz，影响快速接触跟随。

## 常见误区与局限

论文的插值控制目前约 8 Hz。快速接触时，可用于动作修正的触觉采样机会更少。

## 关联页面

- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md) · 对应 Stage 3。
- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2507-17294-vla-touch-enhancing-vision-language-action-model_arxiv_2507_17294.md)
- [官方源码及版本](../../sources/repos/jxbi1010-vla-touch.md)
- [`sources/papers/sun_awesome_touch_2507_17294_vla-touch-enhancing-vision-language-acti.md`](../../sources/papers/sun_awesome_touch_2507_17294_vla-touch-enhancing-vision-language-acti.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2507.17294>
- [arXiv PDF](https://arxiv.org/pdf/2507.17294)：已通读方法部分（实验与附录以略读为准）：§3 Methodology（§3.1 触觉辅助任务规划、§3.2 触觉精修 VLA 策略、Algorithm 1），§4 实验设定略读

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2507.17294)
