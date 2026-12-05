---
type: entity
project_id: seoul-world-model-2
arxiv: "2612.05086"
venue: "arXiv preprint"
project: https://seoul-world-model-2.github.io/
tags: [paper, kaist, naver, world-model, video-generation, geospatial]
status: complete
date: 2026-12-03
updated: 2026-12-05
summary: "把用户对真实地理位置的假设交给智能体，它从影像和城市记录查证约束、规划街面或空中视角，把事件草稿和描述输入自回归视频世界模型。"
original:
  - ../../sources/papers/seoul_world_model_2_arxiv_2612_05086.md
sources:
  - ../../sources/papers/seoul_world_model_2_arxiv_2612_05086.md
  - ../../sources/sites/seoul-world-model-2.md
related:
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
---

# Seoul World Model 2：从街面到空中的真实城市视频推演 / Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky

## 一句话定义

把用户对真实地理位置的假设交给智能体，它从影像和城市记录查证约束、规划街面或空中视角，把事件草稿和描述输入自回归视频世界模型。

## 英文缩写速查

| 缩写 | 英文全称 | 本文意义 |
| --- | --- | --- |
| SWM2 | Seoul World Model 2 | 同一生成器覆盖街面与空中视角 |
| FVD | Fréchet Video Distance | 视频分布指标，越小越好 |
| TF / SF | Teacher Forcing / Self Forcing | 两种历史条件设置，分别对照 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Geon Yeong Park、Gayoung Lee、Jungho Lee、Minhyeok Heo、Minkyung Kwon、Hyunwook Choi、Junho Kim、Jong Chul Ye、Sujung Kim、Jin-Hwa Kim |
| 机构 | KAIST AI、NAVER AI Lab、NAVER LABS、首尔大学 AIIS |
| 论文 | [arXiv:2612.05086v1](https://arxiv.org/abs/2612.05086v1) · [HTML](https://arxiv.org/html/2612.05086v1) · [PDF](https://arxiv.org/pdf/2612.05086v1)，2026-12-03 |
| 开放状态 | 作者项目页提供已录制的推理过程和视频，Code 标注 soon；没有核实到可运行 SWM2 实现、权重或完整数据分发。 |

## 为什么重要

仅用文字描述会与检索到的无事件原图冲突。该系统先把证据支持的变化写进参考图，再渲染时间演变，并让不相关区尽量保持原貌。相较上一代，用户也不必手写轨迹。

## 核心原理

1. 解析地点、事件参数和可接受的视角，从全景图、地形标高、建筑轮廓等检索证据；共享 SceneState 记录假设和推导。
2. 根据事件尺度规划镜头和距离，把影响区域投影到检索视图、局部编辑成多阶段草图，并生成与草图一致的 caption；验证可回退重做。
3. 用几何条件插值扩增稀疏航拍图；统一地面与航拍相机位移的尺度，视频模型按轨迹与对齐参考自回归生成。

### 流程总览

```mermaid
flowchart TD
  A["自然语言问题"] --> B["地点定位与地理证据检索"]
  B --> C["事件约束与相机路线"]
  C --> D["投影区域并编辑草图和描述"]
  D --> E{"证据与草图一致？"}
  E -->|否| C
  E -->|是| F["同一视频模型分段生成"]
```

## 实验与对比

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 论文表 2：街面 FVD（TF） | 511.80 → 372.15（降低 27.3%），Busan 与 Ann Arbor 的平均 | 不是导航成功率；街面相机误差在该设置略退步 |
| 论文表 2：空中相机误差（TF） | 0.2504 → 0.0853（降低 65.9%） | 同 TF 设置，非地图的米制误差 |
| 论文图 6 / 附录 E：66 个城市事件 | 31.8% → 83.3%，从 SWM1 仅文字到 SWM2 草稿加描述 | 按视频事件表现、周边保真和运动等评估，不代表真实灾害预测 |

## 结论

适合探究真实空间约束下的视频推演，但生成结果不能作为交通控制、机器人验证或公共安全决策的地面真值。

## 源码运行时序图

**不适用。** 当前未核实可运行官方实现；上图是根据论文整理的方法流程，不是源码调用时序。

## 工程实践

若用于仿真视觉测试，应固定记录版本、镜头轨迹与事件条件，分别评估空间保真、跨片段一致性和事件执行。需要碰撞体、质量、传感响应时，用经过标定的物理环境另行验证。

## 局限与风险

附录 H 明确物理现实有效性未充分建立：排水能力、结构状态和人的响应常不可观测；参考资料会陈旧，车辆可能在帧间不连续。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)

## 参考来源

- [论文 v1 核读归档](../../sources/papers/seoul_world_model_2_arxiv_2612_05086.md)
- [官方项目与发布状态归档](../../sources/sites/seoul-world-model-2.md)

## 推荐继续阅读

- [阅读原文及评测附录](https://arxiv.org/html/2612.05086v1)
- [查看官方项目](https://seoul-world-model-2.github.io/)
