---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-12
project_id: omniegocap
project: https://kyungwoncho.github.io/OmniEgoCap/
code: https://github.com/KyungWonCho/OmniEgoCap
arxiv: "2512.19283"
venue: "NeurIPS 2026"
summary: "基于头部轨迹和间歇腕观测的离线全身动作重建；序列级体型与可见性编码适配论文验证的多种可穿戴相机。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/omniegocap-2512-19283.md
  - ../../sources/sites/omniegocap.md
  - ../../sources/repos/omniegocap.md
  - ../../sources/papers/sun_awesome_ego_2512_19283_omniegocap-camera-agnostic-sequence-leve.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original:
  - ../../sources/papers/omniegocap-2512-19283.md
---

# OmniEgoCap：设备无关的序列级第一人称全身运动重建

## 一句话定义

首尔大学的 OmniEgoCap 利用头部轨迹及间歇可见的手腕追踪，通过序列级扩散重建全身运动，并通过几何感知增强适应不同设备。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FoV | Field of View | 相机视场 |
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| MPJPE | Mean Per Joint Position Error | 平均关节位置误差 |
| MPS | Machine Perception Services | Aria 机器感知服务 |

## 为什么重要

手腕出视野并不等于信息为零：同一序列中左右手在哪些头部方向出现，能帮助判断相机可见边界。论文 §4.5 的冻结编码器线性探测在采样相机与 AMASS 留出动作上取得 0.740 IoU，对照可见性比例等粗统计为 0.662；该数值不是任意新设备上的手姿态准确率。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 首尔大学 |
| 作者 | Kyungwon Cho、Jeonghyeon Na、Hanbyul Joo |
| 论文 | [arXiv:2512.19283v3](https://arxiv.org/html/2512.19283v3)，NeurIPS 2026 |
| 开源 | [官方代码](https://github.com/KyungWonCho/OmniEgoCap)和 checkpoint 已发布；权重 CC BY-NC 4.0 |

## 流程总览

```mermaid
flowchart TD
    I["第一人称设备"] --> P["头部轨迹与腕部位姿估计"]
    P --> C["规范化条件与手部可见性"]
    C --> E["序列编码：体型与可见性上下文"]
    E --> D["条件扩散：生成身体姿态"]
    D --> A["世界系对齐"]
    A --> O["SMPL-H 全身运动"]
    G["训练：采样相机几何与可见性"] -.-> C
```

输入依赖头部位姿和手腕观测；单目视频需 SLAM / 手部估计及相机到头部标定。Aria 可使用 MPS；Quest 可使用设备自带追踪。不可将其等同于原始视频直接端到端输出。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant P as prepare_input.py
    participant A as 设备适配器
    participant S as sample.py
    participant M as OmniEgoCap
    participant V as visualize.py
    U->>P: Aria MPS 或轨迹和腕部数据
    P->>A: load
    A-->>P: EgoSequence
    P-->>U: 输入 NPZ
    U->>S: 输入 NPZ 与 checkpoint
    S->>M: predict
    M-->>S: SMPL-H 预测
    S-->>U: 预测 NPZ
    U->>V: 输入和预测
    V-->>U: 三维可视化
```

依据官方 [固定提交 fdcbd4a](https://github.com/KyungWonCho/OmniEgoCap/tree/fdcbd4a4497d8816b1d16ef4e0322f699cbea12b) 的三个入口；本轮逐行复核 `prepare_input.py` 和 `sample.py`：`sample.py` 默认启用 guidance optimization，可用 `--no_optimization` 关闭；可视化依赖 SMPL-H。

## 工程实践

先用设备适配器生成 EgoSequence NPZ，检查米制、重力对齐、相机到头部外参、两个腕是否有效，再用 checkpoint 离线预测。表 1 是 AMASS 模拟可见性：默认无优化 MPJPE 81.35 mm，用可选测试时优化为 80.45 mm；可见手位置误差 56.98→29.34 mm，但整段 2.07→5.97 s（RTX 3090 Ti，含优化设置，不是单帧控制延时）。附录 C 的引导只优化手臂关节，按去噪步调节观测和先验权重。

## 评测与指标

论文 OmniEgoDB 使用 4 人、50 段、177 分钟，Xsens 为参考；Aria stereo / RGB、GoPro、Quest 分别是不同评测轨道，序列数不同。表 3 无优化版本 MPJPE 分别为 **106.61、118.11、111.68、110.49 mm**；不同设备数值不可视为同一序列严格配对比较。iPhone 仅列为野外演示。

## 与其他工作对比

| 维度 | 本页 OmniEgoCap | [ReViV](./paper-reviv4d.md) | [EgoPoser](./paper-notebook-egoposer-robust-real-time-egocentric-pose-estima.md) |
|------|-----------------|-----------|-----------|
| 输入 | 头部轨迹 + 间歇可见的手腕观测（需 SLAM / 手部估计或设备追踪） | 单目 egocentric RGB 视频，无需 SLAM 或外接手部模块 | HMD 追踪的头部 + 双手位姿，手在视野外时置 0 |
| 输出 | SMPL-H 全身运动 | 全身、双手、注视、深度与相机轨迹 | 全身姿态 |
| 方法族 | 序列级条件扩散 + 几何感知可见性增强 | 多模态离散 token 的 masked generative Transformer | 全局运动分解 + SlowFast 模块 |
| 跨设备设定 | 训练时采样相机几何，评测覆盖 Aria / GoPro / Quest | 单目可穿戴前视视频 | 头显平台 |
| 开放状态 | 代码与 checkpoint 已发布，权重非商用 | 代码 Apache 2.0，权重非商用 | 已开源（本站为 stub 页） |

- **怎么选：** 已有可靠头部轨迹且需跨多种可穿戴设备时看 OmniEgoCap；只有单目 RGB、还要场景深度与注视时看 ReViV；头显实时化身驱动可对照 EgoPoser。
- **读法：** OmniEgoCap 的 MPJPE 依赖上游头部轨迹与标定，各设备轨道序列不同；与 ReViV 的 PA-MPJPE 口径（逐帧 Procrustes 对齐）也不同，不宜直接横比。

## 结论

**序列上下文和训练时视场变化使同一模型可用于论文评估的多种设备配置。**

1. 头部轨迹质量、相机到头部标定与手部追踪影响实际结果。
2. 论文提出序列级体型与可见性上下文，以利用长期观测。
3. 公开代码及权重便于复现；权重非商用，人体模型和数据另有许可。
4. 已核对论文 v3 正文及 A–N 附录，代码核验是固定版本静态阅读，不是运行复现。

## 局限与风险

作者假设平地，未表达手指关节或手物交互。头部轨迹误差或长时间双手不可见时依赖人体运动先验；附录 N 展示上游跟踪失败和图像外动作恢复的失败例。不要把无须为每设备重新训练解读成无标定，或把小规模真人重建视作已验证机器人动作。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 对照第一视角数据如何提供可用于模仿训练的重建轨迹。
- [ReViV](./paper-reviv4d.md) — 直接从第一人称 RGB 重建多模态信息
- [遥操作](../tasks/teleoperation.md) — 第一人称示教采集
- [Awesome Egocentric Vision](./awesome-egocentric-vision.md) — 原策展索引

## 参考来源

- [论文归档](../../sources/papers/omniegocap-2512-19283.md)
- [项目页归档](../../sources/sites/omniegocap.md)
- [代码归档](../../sources/repos/omniegocap.md)
- [原策展摘录](../../sources/papers/sun_awesome_ego_2512_19283_omniegocap-camera-agnostic-sequence-leve.md)

## 推荐继续阅读

- [论文全文 v3](https://arxiv.org/html/2512.19283v3)
- [官方项目页](https://kyungwoncho.github.io/OmniEgoCap/)
