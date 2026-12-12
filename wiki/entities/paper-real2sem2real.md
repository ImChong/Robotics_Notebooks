---
type: entity
project_id: real2sem2real
tags:
  - paper
  - data-collection
  - demonstration
status: complete
updated: 2026-12-12
arxiv: "2610.28880"
project: https://real2sem2real.github.io/
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../methods/imitation-learning.md
  - ../tasks/teleoperation.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
original: ../../sources/papers/last500-20261212-518.md
sources:
  - ../../sources/papers/last500-20261212-518.md
  - ../../sources/papers/real2sem2real_arxiv_2610_28880.md
  - ../../sources/sites/real2sem2real.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "Real2Sem2Real（arXiv:2610.28880）：Real2Sem2Real通过三维追踪、语义对齐与可行抓取扩增机器人示范；两台真机验证迁移，但仍需物体尺度测量，刚体与接触建模假设限制适用范围。"
---

# Real2Sem2Real（arXiv:2610.28880）

**Real2Sem2Real**（*Real2Sem2Real: 3D Semantic Augmentations for Robot Learning from a Single Human RGB Demonstration*，[arXiv:2610.28880](https://arxiv.org/abs/2610.28880)，[项目页](https://real2sem2real.github.io/)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「示范数据与数据引擎」组。

## 一句话定义

**Real2Sem2Real通过三维追踪、语义对齐与可行抓取扩增机器人示范；两台真机验证迁移，但仍需物体尺度测量，刚体与接触建模假设限制适用范围。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Real2Sem2Real | Real2Sem2Real: 3D Semantic Augmentations for Robot Learning from a Single Human RGB Demonstration | 本文方法 / 基准的简称 |
| 3D | 3D | 三维 |

## 为什么重要

- 一段人类RGB示范，扩展到同类物体实例。
- 开源结论：**待发布**（步骤 2.5，2026-10-29）。项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
    I1[1 段人类 RGB 演示视频] --> A
    I2[手机扫描演示物体] --> B[物体模型<br/>Gaussian splat + DINOv3 特征蒸馏<br/>SAM3 分割, RANSAC 拟合桌面, 缩放到真实高度]
    B --> A[渲染-比较位姿跟踪<br/>损失: rgb / DINOv3 feat / 轮廓 / 深度排序<br/>上直立朝向初始化, 排除手部遮挡像素]
    A --> T[物体 SE3 轨迹 T_t]
    I1 --> H[HaMeR 恢复手部网格<br/>用单目深度对齐到 splat 渲染深度]
    H --> G[手到夹爪映射<br/>取搬运阶段无碰撞的对向抓取 G, 存于物体坐标系]
    I3[少量 cousin 物体照片] --> C[SAM3 + SAM3D / MV-SAM3D<br/>生成 cousin splat 与网格, 缩放到真实高度, 蒸馏 DINOv3]
    C --> S[语义对齐<br/>Semantic ICP: 特征聚类匹配后的 ICP<br/>Task-weighted ICP: VLM 选关键帧与功能区域, 区域点 20 倍加权<br/>投影为绕桌面法线的 yaw]
    T --> X[轨迹迁移 T_t·A 与抓取迁移<br/>抓取做力闭合与碰撞检查]
    G --> X
    S --> X
    X --> K[逆运动学 IK<br/>任意并联夹爪机械臂]
    L[Viser 交互式场景布局 + 相机位姿优化] --> E
    K --> E[Episode 采样: 随机 cousin 组合与新物体位姿<br/>弯折示范轨迹连接新起点与迁移目标]
    E --> SIM[IsaacSim 照片级渲染 或 MuJoCo 接触物理<br/>随机化纹理 / 光照 / 相机]
    SIM --> D[约 2000 条演示, 记录 RGB / 末端位姿 / 夹爪开度]
    D --> P[微调 VLA 策略]
```

图依据：论文 §III-A–F / Fig.1 / Fig.3 / Fig.4

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.28880](https://arxiv.org/abs/2610.28880) |
| **开源** | **待发布** |
| **要点** | Real2Sem2Real通过三维追踪、语义对齐与可行抓取扩增机器人示范；两台真机验证迁移，但仍需物体尺度测量，刚体与接触建模假设限制适用范围。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**一段人类RGB示范，扩展到同类物体实例：Real2Sem2Real通过三维追踪、语义对齐与可行抓取扩增机器人示范；两台真机验证迁移，但仍需物体尺度测量，刚体与接触建模假设限制适用范围。**

1. 开源边界：**待发布** — 项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。
2. 核心机制：Real2Sem2Real通过三维追踪、语义对齐与可行抓取扩增机器人示范；两台真机验证迁移，但仍需物体尺度测量，刚体与接触建模假设限制适用范围。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-518.md)

- [real2sem2real_arxiv_2610_28880.md](../../sources/papers/real2sem2real_arxiv_2610_28880.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.28880](https://arxiv.org/abs/2610.28880)
- [arXiv PDF](https://arxiv.org/pdf/2610.28880)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§II 相关工作、§III 方法（A–F）、§IV-A 实验设定开头

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.28880)
- [项目页](https://real2sem2real.github.io/)


## 原文边界核对

图 8 将 xArm7 与 Franka Panda 两套真实评测分开，图 10 另考察 xArm7 放置任务的数据规模效应。

单条人类示范不代表只使用一条训练轨迹，合成增强后再训练，不同机体和任务协议要单列。

## 工程实践

单条人类示范不代表只使用一条训练轨迹，合成增强后再训练，不同机体和任务协议要单列。


## 局限与风险

单条人类示范不代表只使用一条训练轨迹，合成增强后再训练，不同机体和任务协议要单列。
