---
type: entity
project_id: kv-slam
arxiv: "2612.00050"
venue: "arXiv preprint"
project: https://booksource1.github.io/kv-slam/
institutions: [imperial-college]
tags: [paper, slam, monocular, dense-reconstruction]
status: complete
updated: 2026-12-18
summary: "KV-SLAM 用有界局部 KV 缓存追踪当前图像，在几何支持不足时从全局关键帧地图重建上下文。"
original: ../../sources/papers/kv-slam-arxiv-2612-00050.md
sources:
  - ../../sources/papers/kv-slam-arxiv-2612-00050.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-state-estimation-workflow.md
  - ../overview/navigation-slam-autonomy-stack.md
---

# KV-SLAM：基于灵活缓存的实时单目稠密 SLAM | KV-SLAM: Real-Time SLAM via Flexible KV Caching

## 一句话定义

用冻结的 π³X 从单目 RGB 估计相机位姿和稠密点图，局部缓存只存当前需要的视角，全局关键帧地图则保留长期历史。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| KV | Key–Value | Transformer 注意力的键值缓存 |
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差，本论文在 Sim(3) 对齐后报告 |

## 为什么重要

连续缓存所有历史帧会增大查询成本；只保留最新视角则可能在重访时丢掉已有信息。把缓存与长期地图拆开，可以在返回熟悉场景时复用历史，而不是一味增加关键帧。

## 核心机制

```mermaid
flowchart TD
    A["当前单目 RGB"] --> B["用局部 KV 缓存追踪并预测点图"]
    B --> C{"几何支持足够？"}
    C -->|是| T["输出追踪结果"]
    C -->|否| D["从全局图检索互补的历史视角"]
    D --> E{"纯历史视角重建后验证通过？"}
    E -->|是| T
    E -->|否| F["添加当前关键帧，融合点图并重建缓存"]
    F --> G["相对位姿约束与检索验证的闭环边"]
    G --> H["Sim(3) 图优化更新全局对齐"]
    H --> B
```

- **追踪与复用（§3.1–3.4）：** 用稠密点图匹配评估当前局部几何支持。主要实验用 16 帧容量参数，选择互补视角而不是固定取最近的关键帧。
- **建图与闭环（§3.5–3.6）：** 新关键帧与历史支持视角联合推理；尺度对齐后按置信度融合点图。SALAD 检索候选，用双向点图对应验证后才加闭环边，再由 GTSAM 优化位姿图。

## 工程实践

同一 i9-14900KF 与单 RTX 4090，冻结 π³X，输入约 308² 像素预算。论文表 4 报告的是各数据集的端到端平均吞吐，不是统一相机帧率上限：

| 数据集 | FPS |
|---|---:|
| 7-Scenes | 34.9 |
| TUM RGB-D | 29.5 |
| EuRoC | 26.6 |
| Oxford Spires | 20.7 |
| KITTI | 8.0 |

作者在 EuRoC 报告闭环使 ATE 从 0.128 m 降至 0.098 m；TUM 与 7-Scenes 在报告精度下无变化。项目页跨楼层案例有 16,200 帧，速率 25.6 FPS，与 7-Scenes 口径不同。

## 评测与证据

| 基准 | KV-SLAM 平均 ATE (m) | 口径说明 |
|---|---:|---|
| TUM RGB-D（Table 1） | 0.030 | Sim(3) 对齐，单目 RGB |
| 7-Scenes（Table 1） | 0.045 | Sim(3) 对齐，34.9 FPS 端到端 |
| EuRoC（Table 1） | 0.098 | 11 序列中 10 个进前二；闭环前 0.128 m |
| KITTI（Table 2） | 15.43 | 室外大尺度驾驶序列，8.0 FPS |
| Oxford Spires（Table 2） | 2.67 | 含跨室内外 Keble College 05（1.40 m） |

## 与其他工作对比

在室内基准（Table 1）中，KV-SLAM 在 TUM RGB-D（0.030 m）、7-Scenes（0.045 m）与 EuRoC（0.098 m）均取得最低平均 ATE，优于 DROID-SLAM（0.130 / 0.073 / 0.805 m）、MASt3R-SLAM（0.060 / 0.066 / 0.167 m）、VGGT-SLAM 2.0（0.037 / 0.068 / 0.152 m，EuRoC 降幅约 36%）、LingBot-Map（0.045 / 0.077 / 0.607 m）与 LoGeR（0.087 / 0.076 / 1.113 m）。在室外大尺度基准（Table 2）中，KV-SLAM 在 KITTI（15.43 m）与 Oxford Spires（2.67 m）较最优基线 LoGeR（25.40 / 6.58 m）分别降低 39% 与 59% 的 ATE，并大幅优于同用冻结 $\pi^3$X 骨干的 $\pi^3$X-SLAM（221.68 / 26.02 m），说明有界局部 KV 缓存与按需全局地图重建有效避免了流式推理漂移。

## 结论

KV-SLAM 证明冻结多视图几何基础模型（$\pi^3$X）配合有界局部 KV 缓存与全局关键帧地图检索，无需微调即可在室内外单目场景实现高精度实时稠密 SLAM。

- 对比同骨干基线时需固定分辨率与关键帧预算，不能把 Sim(3) 对齐后的 ATE 当作无对齐绝对米制精度。
- 重访场景优先走历史视角缓存重建与双向点图验证，可复用长期地图而不线性膨胀关键帧数。
- 后端仅做位姿图全局对齐而不对重叠点图做稠密表面融合，对双层表面敏感的下游建图需另加融合后处理。

### 源码运行时序图

不适用。作者项目页的 Code 没有链接；上图为论文方法，不是从可运行源码推得的时序。未做本机复现或 RTX 3070 外推。

## 局限

- EuRoC 和 Oxford Spires 使用去畸变图像；管线后续不接收相机标定，不代表这两组原始图像完全无预处理。
- 点图重叠可能出现双层表面或重影，后端不做稠密地图全局优化；跨会话合并地图仍是未来工作。
- 表 1–2 的 ATE 经过 Sim(3) 对齐；不能据此把系统当成未经对齐的绝对米制测量参考。

## 关联

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人状态估计工作流](../methods/robot-state-estimation-workflow.md)
- [导航与 SLAM 技术栈](../overview/navigation-slam-autonomy-stack.md)

## 参考来源

- [正式预印本与附录](https://arxiv.org/html/2612.00050v1)
- [原文核对归档](../../sources/papers/kv-slam-arxiv-2612-00050.md)

## 继续阅读

- [作者项目页与室内外视频](https://booksource1.github.io/kv-slam/)
