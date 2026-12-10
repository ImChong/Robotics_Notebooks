---
type: entity
tags: [benchmark, stereo-matching, middlebury, computer-vision]
status: complete
updated: 2026-12-10
related:
  - ../methods/stereo-matching-foundation-models.md
  - ./eth3d-stereo-benchmark.md
  - ./paper-nbs-no-bias-stereo.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/sites/middlebury_stereo_benchmark.md
summary: "Middlebury Stereo V3：经典立体匹配评测；S²M²、FoundationStereo、Selective-Stereo 等常在此对比。"
original: ../../sources/sites/middlebury_stereo_benchmark.md
---

# Middlebury Stereo Evaluation

**Middlebury Stereo** [V3 评测](https://vision.middlebury.edu/stereo/eval3/) 是立体匹配领域 **历史最久** 的公开基准之一，实验场景受控、GT 精细，广泛用于比较 **亚像素视差** 算法。[S²M²](https://github.com/junhong-3dv/s2m2)、**FoundationStereo**、**Selective-Stereo** 等论文常报 Middlebury 成绩。

## 一句话定义

**立体匹配领域的「经典考场」——场景多样但规模小于现代驾驶/合成大数据基准。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MVS | Multi-View Stereo | Middlebury 亦含 MVS 评测（与 two-view stereo 不同轨） |
| RMSE | Root Mean Square Error | 部分 Middlebury 指标 |
| bad | Bad Pixel Percentage | 误差超阈值像素占比 |

## 为什么重要

- 为Middlebury Stereo Evaluation研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心信息

| 字段 | 内容 |
|------|------|
| **官网** | <https://vision.middlebury.edu/stereo/> |
| **V3 评测** | <https://vision.middlebury.edu/stereo/eval3/> |

## 机制与架构图

```mermaid
flowchart LR
    Scene["受控实验场景与精细真值 (GT)"] --> Eval["Middlebury Stereo V3 评测"]
    Eval --> Track1["Two-View Stereo 评测轨"]
    Eval --> Track2["Multi-View Stereo (MVS) 评测轨"]
    Track1 & Track2 --> Metrics["定量指标 (bad 误匹配像素占比 / RMSE)"]
    Metrics --> Algos["亚像素视差算法对照 (S2M2 / FoundationStereo / Selective-Stereo)"]
```

## 核心机制

Middlebury Stereo V3：经典立体匹配评测；S²M²、FoundationStereo、Selective-Stereo 等常在此对比。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Visual Servoing（视觉伺服控制）](../methods/visual-servoing.md) — 受控双目视差可作视觉反馈的深度模块对照，闭环控制仍需核对尺度、标定和在线延迟。

- [立体匹配生态](../methods/stereo-matching-foundation-models.md)
- [ETH3D](./eth3d-stereo-benchmark.md) / [KITTI](./kitti-stereo-benchmark.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页是**模块级**视差精度评测，不落在该闭环 ①–④ 任一层；场景受控、规模小，刷 bad 指标更不能外推到闭环 ③ 层的任务成功率

## 参考来源

- [Middlebury 站点归档](../../sources/sites/middlebury_stereo_benchmark.md)

## 推荐继续阅读

- Middlebury V3：<https://vision.middlebury.edu/stereo/eval3/>
