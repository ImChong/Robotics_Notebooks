---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2601.21282"
venue: "arXiv 2026"
summary: "Provides a more fine‑grained and scalable framework through concept‑specific evaluation, rigorously assessing the physical reasoning capabilities of video generation and world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2601_21282_worldbench-disambiguating-physics-for-di.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2601-21282-worldbench-disambiguating-physics-for-diagnostic_arxiv_2601_21282.md
  - ../../sources/sites/worldbench-world-bench-github-io.md
  - ../../sources/repos/worldbench_eval_code.md
original:
  - ../../sources/papers/sa-2601-21282-worldbench-disambiguating-physics-for-diagnostic_arxiv_2601_21282.md
authors:
  - "Rishi Upadhyay"
  - "Howard Zhang"
  - "Jim Solomon"
  - "Ayush Agrawal"
  - "Yunhao Ba"
  - "Alex Wong"
  - "Celso M de Melo"
  - "Achuta Kadambi"
institutions: [ucla, yale, arl]
---

# WorldBench

**WorldBench: Benchmarking Physical Understanding of World Models by Isolating Physics Concepts** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 050/571** 篇，分组 **115 Benchmarks for World Model Simulation**。

> 署名核对（2027-01-02）：[arXiv:2601.21282v2 作者元数据](https://arxiv.org/abs/2601.21282v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2601.21282v2) 中明确匹配的已注册机构：UCLA、Yale University、DEVCOM Army Research Laboratory。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Provides a more fine‑grained and scalable framework through concept‑specific evaluation, rigorously assessing the physical reasoning capabilities of video generation and world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Provides a more fine‑grained and scalable framework through concept‑specific evaluation, rigorously assessing the physical reasoning capabilities of video generation and world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    GEN["数据生成：Kubric（底层 PyBullet + Blender）<br/>输出 RGB、深度、法线、分割、光流等"] --> IN["初始帧 / 短输入视频"]
    IN --> WFM["世界基础模型（WFM）/ 图生视频模型<br/>补全生成后续视频"]
    WFM --> V["生成视频"]
    subgraph S1["子集1：直觉物理（Physical Principles）"]
        GT1["真值分割 → 首帧各物体 bounding box"] --> SAM["SAM2 以 box 提示，逐帧传播物体掩码"]
        V --> SAM
        SAM --> M1["与真值掩码比较：前景 mIoU<br/>背景 RMSE（衡量背景保持）"]
    end
    subgraph S2["子集2：物理参数估计（重力 / 摩擦 / 粘度）"]
        CB["棋盘格标定：相机内参 + 每段视频外参"] --> POS["SAM2 跟踪物体（人工选提示点）<br/>掩码质心 + 恒定深度 → 3D 位置"]
        V --> POS
        POS --> FIT["曲线拟合：二次拟合得加速度<br/>线性拟合斜率得终端速度"]
        FIT --> PAR["换算物理参数：g、摩擦系数、粘度<br/>与真值或可接受范围比较"]
    end
    V --> S1
    V --> S2
```

图依据：论文 §3（Benchmark）、§3.1.1 与 §3.2.1（两个子集的 Evaluation Methodology）、Fig.1、Fig.2；本图画的是基准的评测流程，不是被测模型的结构。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 050/571 |
| 分组 | 115 Benchmarks for World Model Simulation |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2601.21282> |

## 核心机制（归纳）

WorldBench 用同一场景隔离要检验的物理概念，并从生成视频提取分割、加速度或终端速度。

## 评测与指标

直觉物理含 469 段，参数估计含 279 段。前者用 SAM2 的前景 mIoU 和背景 RMSE，后者按标定轨迹拟合重力、摩擦和黏度。表 3 真实自由落体估得 9.78±0.38 m/s²，Cosmos 2 2B 为 8.927±4.791 m/s²。附录 E 手标分割与 SAM2 的 mIoU 为 0.9445。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

绝对参数和材料对排序可定位生成视频中不同类型的物理误差。

- 检查已标定相机、帧率和前景跟踪。
- 按真值视频验证测量流程，再计生成视频误差。
- 把前景 mIoU、背景 RMSE 与物理参数的平均及方差单列。

## 原文核对

通读第 1–5 节、表 1–5 和附录 A–F，涵盖标定、样例、文本子集、SAM2 验证和材料排序。

[论文 PDF](https://arxiv.org/pdf/2601.21282v2) · [原文归档](../../sources/papers/sa-2601-21282-worldbench-disambiguating-physics-for-diagnostic_arxiv_2601_21282.md)

## 源码运行时序图

官网按钮标为 Code soon，官方数据卡单独提供了压缩包。图覆盖 `perfectphysics/run_viscosity_pipeline.py` 的实拍黏度评测。

```mermaid
sequenceDiagram
    participant B as run_viscosity_pipeline.py
    participant P as viscosity_pipeline.run_pipeline
    participant S as SAM2 与标定投影
    participant R as 终端速度拟合
    participant F as 参数结果 CSV
    B->>B: 读取视频文件夹、材料参数和提示点
    B->>P: 传入视频、相机内参与球体参数
    P->>S: 标定外参并分割跟踪球体
    S-->>P: 反投影质心并返回三维轨迹
    P->>R: 按时间戳拟合轨迹尾段
    R-->>P: 返回终端速度并换算黏度
    P-->>B: 返回单段视频的速度和黏度
    B->>F: 追加逐视频结果
```

- [评测源码包](https://drive.google.com/file/d/1TNHfV-mKiidl1_eFWJyctBOodWJnCajA/view)

## 工程实践

区分视频续写与静图生成的输入帧数。真实与合成结果分表，报告逐次拟合的离散度。附录 F 的相对排序中，模型对若干摩擦材料有区分，黏度排序通常接近随机。

## 常见误区与局限

直觉物理源码包仍含路径与提示词占位，其 `mIoU` 字段调用的是 Dice 函数。参数估计依赖场景的固定深度与标定条件。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [项目页归档](../../sources/sites/worldbench-world-bench-github-io.md)
- [源码包归档](../../sources/repos/worldbench_eval_code.md)

- [原文归档](../../sources/papers/sa-2601-21282-worldbench-disambiguating-physics-for-diagnostic_arxiv_2601_21282.md)
- [`sources/papers/sun_awesome_wm_2601_21282_worldbench-disambiguating-physics-for-di.md`](../../sources/papers/sun_awesome_wm_2601_21282_worldbench-disambiguating-physics-for-di.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2601.21282>
- [arXiv PDF](https://arxiv.org/pdf/2601.21282)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 Benchmark（3.1-3.2，含两处 Evaluation Methodology）。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2601.21282)
