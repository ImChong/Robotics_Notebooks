---
type: entity
tags:
  - paper
  - vla
  - camera-robustness
  - novel-view
status: complete
updated: 2026-09-25
arxiv: "2603.05868"
related:
  - ../methods/vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md
sources:
  - ../../sources/papers/anycam-vla_arxiv_2603_05868.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md
summary: "零样本相机适配 VLA：测试时用前馈新视角合成将画面转为接近训练相机配置，无需增数据或改结构（IROS 2026）。"
original:
  - ../../sources/papers/anycam-vla_arxiv_2603_05868.md
---

# AnyCamVLA（arXiv:2603.05868）

**AnyCamVLA**（[arXiv:2603.05868](https://arxiv.org/abs/2603.05868)）收录于 [多模空间 · 一周 VLA 研究趋势简析（2026.08.10–08.16）第一篇](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) **空间感知** 段。

## 一句话定义

**零样本相机适配 VLA：测试时用前馈新视角合成将画面转为接近训练相机配置，无需增数据或改结构（IROS 2026）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| VLN | Vision-Language Navigation | 视觉–语言导航 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| TTT | Test-Time Training | 部署阶段无标注数据的在线适配 |

## 为什么重要

- 零样本相机适配 VLA：测试时用前馈新视角合成将画面转为接近训练相机配置，无需增数据或改结构（IROS 2026）。
- 开源状态：**待核实**（步骤 2.5，入库日 2026-09-19）。
- 与 [vla weekly trends 2026 08 10 part1 technology map](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md) 同批工作可横向对照。

## 流程总览

```mermaid
flowchart LR
    TR["训练阶段：VLA π_θ 用训练相机 C_train 的图像 + 语言 l 训练<br/>(保持冻结，不重训、不微调)"]
    A["(1) 采集测试相机 C_test 图像 I_test"] --> F["(2) 相机适配模块 F<br/>前馈 Novel View Synthesis (LVSM)<br/>输入: I_test, C_test, C_train"]
    F --> B["合成「训练视角」图像 Î_train"]
    B --> P["(3) 冻结的 VLA π_θ<br/>+ 语言指令 l"]
    P --> ACT["(4) 动作 a_t 执行到机器人"]
    TR -.-> P
```

图依据：论文 §III-A 问题设定、§III-B 零样本相机适配（式 (1)–(3)、推理四步流程）

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2603.05868](https://arxiv.org/abs/2603.05868) |
| **项目页** | https://heo0224.github.io/AnyCamVLA |
| **开源** | **待核实** |
| **文内评测** | LIBERO、LIBERO-Plus；实机 Franka Panda |

## 源码运行时序图

**不适用**（截至入库日未提供可运行官方代码入口，或仓库尚未公开）。


## 实验与评测

- **文内口径：** LIBERO、LIBERO-Plus；实机 Franka Panda
- **读法：** 本页为 [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) 摘要；逐项指标以 **原文 PDF** 为准。

## 与其他工作对比

> 下表只做**定位对照**：本页与下列同批各页均为 [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) 的索引级摘要，未逐条核对原文实验表，彼此**不共享同一评测协议**，不可据此横比数字。

| 对照 | 差异读法 |
|------|----------|
| [Cross-View Action Consistency](./paper-cross-view-action-consistency-vla.md) | 同批同题（相机位姿一变策略就掉点），**介入时机相反**：本文在**测试期**把观测合成回训练相机配置，那条在**训练期**用跨视角流匹配一致性把策略练成视角不敏感。本文免训、可套在已有策略上，代价是推理多一次视角合成；那条要重训，但部署零额外开销 |
| [WNM-3D](./paper-wnm-3d-vln.md) | 同批「空间感知」段的另一条，抽象轴不同：本文修的是**图像层**的视角错配，WNM-3D 换的是**表征层**（3D 场景条件替代 2D 条件）。图像层改法部署更轻，表征层改法从根上不依赖某个相机摆位 |
| [VLA Depth Decodability](./paper-vla-action-post-training-depth-decodability.md) | 本文是在**补**几何一致性，那条诊断的是几何信息**为什么会缺**（动作后训练削弱深度可解码性）。合读的判据是：该在输入端补，还是该护住骨干里已有的几何表征 |
| [Sim2Real](../concepts/sim2real.md) | 相机内外参错配是「换场地就掉点」的常见落点；本文把它当**渲染域的可补偿偏移**处理，与视角随机化一族的取舍是「推理多一次合成」vs「训练多一批数据」 |

## 结论

**AnyCamVLA 适合作为本期「空间感知」路线的快速索引页。**

1. 核心贡献：零样本相机适配 VLA：测试时用前馈新视角合成将画面转为接近训练相机配置，无需增数据或改结构（IROS 2026）。
2. 开源结论：**待核实** — 以项目页/仓库实际链接为准。
3. 横向对照见 [技术地图](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md)，避免与同 arXiv 重复造页。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [一周 VLA 趋势技术地图](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md)
- [Generative World Models](../methods/generative-world-models.md)

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part1.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md)
- [arXiv:2603.05868](https://arxiv.org/abs/2603.05868)
- [arXiv PDF](https://arxiv.org/pdf/2603.05868)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§III 方法（A 问题设定、B 前馈新视角合成相机适配）；§IV 实验略读

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [arXiv PDF](https://arxiv.org/pdf/2603.05868)

## 工程实践
先读出训练相机基准并核对目标画面有足够重叠视野，再分别测试固定相机和腕部相机位姿扰动，不要只比较合成帧观感；同一 VLA 和动作坐标下记录任务结果。

## 局限
这是对可重建视角的输入适配，不能恢复源视野完全缺失的接触证据；视图合成出错也会直接传给冻结的策略。

## 推荐继续阅读
[视觉语言动作模型](../methods/vla.md) · [基于视觉的三维重建](../methods/visual-3d-reconstruction.md)。
