---
type: entity
tags: [benchmark, stereo-matching, depth-estimation, eth3d, computer-vision]
status: complete
updated: 2026-12-12
related:
  - ./paper-nbs-no-bias-stereo.md
  - ../methods/stereo-matching-foundation-models.md
  - ./middlebury-stereo-benchmark.md
  - ./kitti-stereo-benchmark.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/sites/eth3d_stereo_benchmark.md
summary: "ETH3D Low-res Two-View：用室内外校正双目对评估左目视差，按测试划分、掩码、覆盖率和阈值对齐指标。"
original: ../../sources/sites/eth3d_stereo_benchmark.md
---

# ETH3D Two-View Stereo Benchmark

**ETH3D** [Low-res Two-View](https://www.eth3d.net/low_res_two_view) 用室内外校正双目对评估左目视差。不要与同站的 High-res Multi-View 点云评测混称「高分辨率两视图」。

## 一句话定义

**在指定掩码和预测覆盖率下，比较校正双目估计的左目像素视差与官方真值。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ETH3D | ETH 3D Vision Benchmark | 苏黎世联邦理工 3D 视觉基准套件 |
| PFM | Portable Float Map | 保存浮点视差图 |
| bad@X | Bad Pixel @ X px | 误差 > X 的像素比例 |
| OOD | Out-of-Distribution | SimpleProc 等程序生成集与之互补 |

## 核心信息

| 字段 | 内容 |
|------|------|
| **官网** | <https://www.eth3d.net/low_res_two_view> |
| **数据** | <https://www.eth3d.net/datasets> |
| **指标** | AvgErr／RMS 以像素计，Bad@X 以百分比计，另报误差分位数和覆盖率 |

## 为什么重要

这是视差组件而非机器人闭环基准。看起来相同的 bad@1 数字，如果一组只算双目共同可见像素，另一组还算左目独立可见像素，就不能直接排在一起。

## 核心机制

- 输入含校正图像、相机参数与 Middlebury V3 风格的 `calib.txt`。官方另附 COLMAP 格式参数；`calib.txt` 的视差范围占位值是图宽，不是逐场景实测最大视差。
- 训练集左目真值为 `disp0GT.pfm`，非遮挡掩码为 `mask0nocc.png`；all 为所有有真值像素，non-occluded 只取双目共同可见的真值像素。
- 官方表还按 dense/覆盖阈值筛选，与 train/test、mask、指标同时记录；bad@X 表示绝对视差误差严格大于 X 像素的比例，不能将它当作像素单位。

## 机制与架构图

```mermaid
flowchart LR
    A["校正双目与标定"] --> B["估计左目视差 PFM"]
    B --> C["和左目真值逐像素对照"]
    D["选择 mask 并记录覆盖率"] --> C
    C --> E["Bad@X、均值、RMS、分位数"]
```

## 源码运行时序图

官方 [ETH3DTwoViewEvaluation](https://github.com/ETH3D/two-view-evaluation/blob/42af334d3e839687d69b442da2624b608efda031/src/main.cc#L673) 本地评测入口静态核对；没有提交结果，也没有复跑榜单。

```mermaid
sequenceDiagram
    participant U as ETH3DTwoViewEvaluation CLI
    participant R as PFM 与 PNG 读取
    participant C as ComputeMetrics
    participant O as OutputMetrics
    U->>R: 读取预测、真值和非遮挡掩码
    R-->>U: 提供同尺寸输入
    U->>C: limit_to_nocc=true
    C-->>U: 返回 nonocc 指标和覆盖率
    U->>O: 输出 nonocc
    U->>C: limit_to_nocc=false
    C-->>U: 返回 all 指标和覆盖率
    U->>O: 输出 all
```

## 工程实践

- 用训练集真值复算第一份结果，再检查输出图的分辨率、左/右方向和无效值约定；仅用稀疏结果提高像素指标时，同时报覆盖率。
- 对外给出划分、指标、掩码与查询日期；机器人接入后另测相机标定、深度抖动、端到端延迟与闭环成功率。

## 局限与风险

该轨测试集不公开真值；本地只对有真值的数据评测。榜单更新，不能用单篇论文的报告证明任意时点所有口径均第一。

## 关联页面

- [NBS](./paper-nbs-no-bias-stereo.md) — ETH3D 榜锚论文
- [立体匹配生态](../methods/stereo-matching-foundation-models.md)
- [Middlebury](./middlebury-stereo-benchmark.md) / [KITTI](./kitti-stereo-benchmark.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页是**模块级**视差精度评测，不落在该闭环 ①–④ 任一层；EPE/bad@X 改善只说明深度栈更准，是否真提升任务表现仍要回到闭环 ③ 层的策略成功率去测
- [Visual Servoing（视觉伺服控制）](../methods/visual-servoing.md) — 将深度模块接入视觉控制时还须测标定、延迟与闭环误差；EPE/bad@X 不能替代任务指标。

## 参考来源

- [ETH3D 站点归档](../../sources/sites/eth3d_stereo_benchmark.md)
- ETH3D 官网：<https://www.eth3d.net/>

## 推荐继续阅读

- Two-view leaderboard：<https://www.eth3d.net/low_res_two_view>
