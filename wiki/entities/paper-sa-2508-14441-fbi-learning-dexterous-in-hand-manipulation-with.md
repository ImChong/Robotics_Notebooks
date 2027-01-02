---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2508.14441"
venue: "arXiv 2025"
summary: "Flow Before Imitation (FBI) framework dynamically fuses tactile interactions with visual observations through motion dynamics; transformer-based interaction module with one-step diffusion policy for real-time execution."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2508_14441_fbi-learning-dexterous-in-hand-manipulat.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/papers/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with_arxiv_2508_14441.md
  - ../../sources/sites/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with-project.md
original:
  - ../../sources/papers/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with_arxiv_2508_14441.md
authors:
  - "Yijin Chen"
  - "Wenqiang Xu"
  - "Zhenjun Yu"
  - "Tutian Tang"
  - "Yutong Li"
  - "Siqiong Yao"
  - "Cewu Lu"
institutions: [sjtu]
---

# FBI

**FBI: Learning Dexterous In-hand Manipulation with Dynamic Visuotactile Shortcut Policy** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 021/065** 篇，分组 **51 Imitation Learning with Tactile Feedback**。

> 署名核对（2027-01-02）：[arXiv:2508.14441v1 作者元数据](https://arxiv.org/abs/2508.14441v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2508.14441v1) 中明确匹配的已注册机构：Shanghai Jiao Tong University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Flow Before Imitation (FBI) framework dynamically fuses tactile interactions with visual observations through motion dynamics; transformer-based interaction module with one-step diffusion policy for real-time execution.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Flow Before Imitation (FBI) framework dynamically fuses tactile interactions with visual observations through motion dynamics; transformer-based interaction module with one-step diffusion policy for real-time execution.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["机器人状态 s_t-1, s_t"] --> B["状态编码器 (3 层 MLP)<br/>特征 F_s"]
    C["点云 P_t-1, P_t<br/>(裁剪+降采样)"] --> D["视觉编码器 (MLP+max-pool)<br/>特征 F_v"]
    C --> E["Flow2Tactile 模块<br/>shortcut 模型预测物体点流 f_t-1→t"]
    E --> F["Transformer searching T_s<br/>结合接触关键点坐标 K_t 预测触觉 R_t"]
    G["真实触觉读数 R_t (有传感器时)"] --> H["触觉编码器 (4 层 MLP)<br/>特征 F_tac"]
    F -. "纯视觉模式替代" .-> H
    D --> I["Transformer 融合<br/>F_v 作 template, F_tac 作 searching"]
    H --> I
    I --> J["与 F_v 拼接 -> F_fuse"]
    D --> J
    B --> K["条件 C = F_s + F_fuse"]
    J --> K
    K --> L["Shortcut Model (flow matching, U-Net)<br/>一步采样动作序列 A_t"]
```

图依据：论文 §III Method（III-A/B/C）/ Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 021/065 |
| 分组 | 51 Imitation Learning with Tactile Feedback |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2508.14441> |

## 核心机制（归纳）

FBI 可使用视觉估计的接触点或手上的触觉测量，将接触信息与机器人状态输入手内操作策略。

## 评测与指标

表 II 的真机平均成功率为纯视觉 33.5%、实测触觉 35.0%、最佳基线 ManiCM 18.5%，每任务 20 次。纯视觉用相邻点云流推断 456 个接触点，实测触觉路径可跳过该模块。图 9 的模型时延与含传输的控制周期分别统计。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-touch-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

作者的四项实机评测显示了视觉估计接触作为策略输入的效果。

- 把估计接触和实测触觉两个版本分开报告。
- 保留每任务试验数与当前训练样本范围。
- 把模型推理延迟与控制回路延迟分开计时。

## 原文核对

通读正文第 I–V 节、表 I–VII 与图 1–9。

[论文 PDF](https://arxiv.org/pdf/2508.14441v1) · [原文归档](../../sources/papers/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with_arxiv_2508_14441.md)

## 源码运行时序图

**待核对**。论文称模型与代码由项目页提供，已检查可公开访问的项目页与链接，未能定位可运行仓库。

> 核对依据（2026-12-09）：<https://sites.google.com/view/dex-fbi>、<https://arxiv.org/abs/2508.14441v1>。

## 工程实践

区分预测接触和实测接触的延迟预算。真实任务接近成功阈值时仍要检查传感映射与打滑。

## 常见误区与局限

视角、点云流或遮挡改变时，估计接触与实测接触可能出现不同误差。作者项目页的运行仓仍待定位。

## 关联页面

- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md) · 对应 Stage 3。
- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with_arxiv_2508_14441.md)
- [官方项目页核对](../../sources/sites/sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with-project.md)
- [`sources/papers/sun_awesome_touch_2508_14441_fbi-learning-dexterous-in-hand-manipulat.md`](../../sources/papers/sun_awesome_touch_2508_14441_fbi-learning-dexterous-in-hand-manipulat.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2508.14441>
- [arXiv PDF](https://arxiv.org/pdf/2508.14441)：已通读方法部分（实验与附录以略读为准）：§III 方法（III-A 至 III-C）、§IV 实验设定

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2508.14441)
