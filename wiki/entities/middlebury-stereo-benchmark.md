---
type: entity
tags: [benchmark, stereo-matching, middlebury, computer-vision]
status: complete
updated: 2026-12-12
related:
  - ../methods/stereo-matching-foundation-models.md
  - ./eth3d-stereo-benchmark.md
  - ./paper-nbs-no-bias-stereo.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/sites/middlebury_stereo_benchmark.md
summary: "Middlebury Stereo V3：30 对双目图像；训练集公开真值；可提交不同分辨率但官方统一全分辨率评分。"
original: ../../sources/sites/middlebury_stereo_benchmark.md
---

# Middlebury Stereo Evaluation

**Middlebury Stereo V3** [官方评测](https://vision.middlebury.edu/stereo/eval3/) 比较高分辨率两视图左目视差。15 对训练和 15 对测试图像；不是 Middlebury 多视图重建评测。

## 一句话定义

**以高分辨率校准立体对和左目视差真值为基础，在不同掩码及稀疏/稠密口径下测像素误差。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PFM | Portable Float Map | 左目浮点视差存储格式 |
| RMS | Root Mean Square | 像素视差误差的均方根 |
| bad | Bad Pixel Percentage | 误差超阈值像素占比 |

## 为什么重要

真实双目标定并不完美。部分样例有残余垂直视差，另有曝光、光照变化；在高度理想化的极线对齐数据上表现好，不代表这些场景上同样稳健。

## 核心信息

| 字段 | 内容 |
| --- | --- |
| [协议](https://vision.middlebury.edu/stereo/eval3/MiddEval3-newFeatures.html) | 左目浮点 PFM；F/H/Q 均可提交，官方总按全分辨率计算 |
| [数据与 SDK](https://vision.middlebury.edu/stereo/submit3/) | 15+15 对；只公开训练真值；本地 SDK 可评训练集 |
| 排名口径 | 默认 bad2.0、nonocc；可切换 dense/sparse 以及 all；总结果为按权重合成的指标值，而非平均名次 |

## 核心机制

半分辨率、四分之一分辨率的预测需适配全分辨率坐标和视差尺度；稀疏输出与稠密输出分别解释。官方协议对三个旧场景做整数视差舍入，并按各自已知视差上限裁剪。

## 机制与架构图

```mermaid
flowchart LR
    A["校准图像、F/H/Q"] --> B["生成左目视差 PFM"]
    B --> C["按全分辨率坐标及尺度比较真值"]
    D["选择非遮挡或全部真值像素"] --> C
    C --> E["Bad@X、绝对误差、RMS 与分位数"]
```

## 源码运行时序图

这是公开 [MiddEval3 SDK 1.6](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3/README.txt) 的本地训练集路径，不是现行在线提交服务的内部时序。[镜像脚本](https://github.com/pengxutao/Middlebury/blob/9882560a2674d8264e7880002dc7c86ac56c095e/runevalF) 与 [evaldisp.cpp](https://github.com/pengxutao/Middlebury/blob/9882560a2674d8264e7880002dc7c86ac56c095e/code/evaldisp.cpp) 用于静态对照；未验证官方 ZIP 与镜像的二进制一致性。

```mermaid
sequenceDiagram
    participant U as runevalF
    participant E as evaldisp
    participant I as PFM 与掩码文件
    U->>E: 传入预测、全分辨率真值、阈值与掩码
    E->>I: ReadImageVerb 读取输入
    I-->>E: 预测与对应的 F 真值
    E->>E: 按分辨率索引和视差倍率比较
    E-->>U: 返回阈值错误比例、无效比例与平均误差
```

## 工程实践

- 若要对照官方尺度，使用训练集的全分辨率真值路径 `runevalF`；同分辨率的 `runeval` 用于调参，结果不保证与官方榜单完全一致。
- 对每条报告保留测试划分、原始推理分辨率、掩码、dense/sparse 及阈值，不与相同阈值但不同图像尺度的指标直接相减。

## 局限与风险

测试真值不公开，线上上传需经批准的账号；本次只做公开协议和 SDK 静态核查，不尝试登录或上传。亚像素视差误差不等于机器人任务成功率。

## 关联页面

- [Visual Servoing（视觉伺服控制）](../methods/visual-servoing.md) — 受控双目视差可作视觉反馈的深度模块对照，闭环控制仍需核对尺度、标定和在线延迟。

- [立体匹配生态](../methods/stereo-matching-foundation-models.md)
- [ETH3D](./eth3d-stereo-benchmark.md) / [KITTI](./kitti-stereo-benchmark.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页是**模块级**视差精度评测，不落在该闭环 ①–④ 任一层；场景受控、规模小，刷 bad 指标更不能外推到闭环 ③ 层的任务成功率

## 参考来源

- [Middlebury 站点归档](../../sources/sites/middlebury_stereo_benchmark.md)

## 推荐继续阅读

- Middlebury V3：<https://vision.middlebury.edu/stereo/eval3/>
