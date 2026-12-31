---
type: entity
project_id: r2-point-cloud-registration
tags: [paper, point-cloud, registration, lidar, 3d-perception, transformer, xjtu, nankai]
status: complete
updated: 2026-12-31
arxiv: "2612.37025"
project: https://dengh293.github.io/r2-project-page/
code: https://github.com/DengH293/R2
weights: https://huggingface.co/Dh293/R2
original:
  - ../../sources/papers/r2_arxiv_2612_37025.md
sources:
  - ../../sources/papers/r2_arxiv_2612_37025.md
  - ../../sources/sites/r2-project-page.md
  - ../../sources/repos/r2-registration.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/lidar-odometry-fusion.md
summary: "R² 用一遍前向把两幅部分点云预测到对称中间坐标系，跨视图角度监督稳定低重叠匹配，再以互为最近邻和 Kabsch SVD 解相对刚体姿态；在 RTX3090 上 3DLoMatch 81.63% RR、59 ms/对，不含预处理。"
---

# R²：共享几何回归式点云配准

## 一句话定义

把源和目标扫描的已观测三维锚点回归到同一个由输入对决定的坐标空间，在该空间建立对应，再从对应的原始度量坐标闭式求相对刚体位姿，而不是预测局部描述子或反复精炼变换。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FPS | Farthest Point Sampling | 最远点采样，控制锚点规模 |
| MNN | Mutual Nearest Neighbors | 互为最近邻，选两视图匹配 |
| SVD | Singular Value Decomposition | Kabsch 闭式求旋转 |
| DCS | Deep Canonical Supervision | 中间层坐标与关系监督 |
| RR / RRE / RTE | Registration Recall / Relative Rotation Error / Relative Translation Error | 室内配准召回、相对旋转和平移误差 |
| TTA | Test-Time Augmentation | 共同旋转输入后多次前向和残差筛选 |

## 为什么重要

在部分观察、密度不同、遮挡的场景中，局部几何的高相似度可能产生错误对应。R² 直接约束两个视图的相对结构，使低重叠配准不只由逐点坐标误差决定。这可作为重建与 LiDAR 定位系统的成对配准模块候选，但不是完整 SLAM 或动态环境跟踪。

## 核心信息

| 字段 | 内容 |
|---|---|
| 标题 | R²: Geometric Regressors Are Effective Point Cloud Registration Learners |
| 作者 | Hao Deng、Xiangtai Yang、Runzhao Yao、Hao Hu、Zhiqiang Tian、Lin Wang、Shaoyi Du |
| 机构 | 西安交通大学、南开大学、西北大学（Northwest University，中国西安） |
| 出处 | arXiv v1 2026-12-22；ICLR 2027 接收（作者 arXiv 备注与官网） |
| 输入 / 输出 | 两组部分三维点云 → 源到目标 SE(3) |
| 发布状态 | 2026-12-31 复核：arXiv v1 未变化，官方中英文项目页与 README 已开放；MIT 训练与评测代码、三种权重文件元数据可访问；未运行 GPU 代码 |

## 核心原理

1. 共同中心与尺度归一化，使用训练时 GT 相对位姿 `R*, t*` 定义共享坐标：源点加 `0.5 R*ᵀ t̄*`，目标点 `R*ᵀ(p̄_t−0.5t̄*)`；另选目标参考时整体再旋转。平移分摊并非把旋转也对半插值。
2. 稀疏卷积提局部几何，FPS 取每视图1500锚点（室内默认），用最近体素代表点特征与坐标和参考标识构成 token。
3. 视图内注意力整合各自观测，跨两视图注意力协调共同布局，连续坐标回归头输出两组预测锚点。
4. 监督 all-anchor MSE，并在 GT canonical 空间构造 KNN，从相反视图取两个不同邻居；余弦差绝对值超容差的部分才平方。中间层4/8/12也施加坐标与角度监督。位姿标签是必需的，不需人工逐点对应。
5. 预测空间取 MNN，取回源、目标未归一化点坐标，以 Kabsch/SVD 解刚体变换；默认无 RANSAC。原输入位置/尺度用于求解，不把回归坐标当作真实场景的度量估计。

### 流程总览

```mermaid
flowchart TB
  S["源点云"] --> A["双视图归一化与稀疏编码"]
  T["目标点云"] --> A
  A --> B["FPS 锚点及坐标与参考标识"]
  B --> C["交替视图内和跨视图注意力"]
  C --> D["共享坐标回归"]
  GT["训练 GT 相对位姿"] --> L["所有锚点 MSE 与跨视图角度耦合"]
  D --> L
  L -. "训练期反传" .-> C
  D --> M["共享空间 MNN"]
  B --> P["原始度量坐标索引"]
  P --> R["Kabsch SVD"]
  M --> R --> O["源到目标 SE(3)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as evaluate.py
  participant D as eval_3dmatch.run_eval
  participant N as R2.forward
  participant G as 稀疏编码与采样
  participant A as AlternatingTransformer
  participant K as register
  E->>D: load_config 后按数据集分派
  D->>D: 严格载入 checkpoint 和官方对列表
  D->>N: 体素化后的归一化输入和索引
  N->>G: local_geom、采样、最近邻分配特征
  G-->>N: 锚点与局部特征
  N->>A: 特征和坐标嵌入及参考标识
  A-->>N: 联合特征
  N-->>D: pred_all 和 idx_ds
  D->>K: 预测共享坐标和原始度量坐标
  K->>K: mutual_nearest_neighbors 与 estimate_transform
  K-->>D: 相对位姿和对应数量
  D->>D: GT 日志与协方差评测
```

核读 [evaluate.py](https://github.com/DengH293/R2/blob/main/evaluate.py)、[R2.forward](https://github.com/DengH293/R2/blob/main/r2/models/r2.py)、[eval_3dmatch.py](https://github.com/DengH293/R2/blob/main/r2/engines/eval_3dmatch.py)。TTA 使用另外的 `r2.tta` 入口而非室内 `evaluate.py --tta`；最多33个候选旋转，双视图共用旋转，残差门控选取结果。

## 工程实践

- 按 [源码归档](../../sources/repos/r2-registration.md) 安装 Linux/CUDA12.4、PyTorch2.5.0、spconv、FlashAttention 和 pointops；第三方 PARE-Net 点云与 GeoTransformer 元数据需独立准备。训练裁剪需要 overlap masks。
- 原论文室内 checkpoint 可用 README 的 `scripts/eval_3dmatch_tta.sh`，设置 `R2_CONFIG=configs/r2_3dmatch_original.py` 和 `R2_CHECKPOINT=checkpoints/r2_3dmatch_original.pth`，也可通过 `evaluate.py` 单次评估。KITTI 为另外的权重。
- [官方中文 README](https://github.com/DengH293/R2/blob/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0/README.zh-CN.md) 提供安装、数据准备、评测与训练命令。作者报告 Retrained 室内模型双 RTX4090、全局 batch 16、200 epoch 用时约33小时10分钟（含验证和检查点）；约66.3 GPU·小时是按卡数乘墙钟时长估算，不是测得的纯计算时间。四 GPU 每卡 batch 4 维持全局16，未报告同等收敛时长。恢复训练/初始化权重参数分别为 `--resume`/`--weight`，用于 `torchrun train.py` 入口。
- 原配置模型16层、512宽度、8头；AdamW lr2e-4，200 epoch，batch/GPU8，MSE权重10、角度1；新发布再训把角度权重增至10，仍200 epoch，是不同权重。HF 文件树三个 state_dict 约254 MB/个（但推理显存远大于权重存储值）。
- TTA 残差定义为每视图输入对其预测坐标的刚体拟合归一化 RMSE，取两者最大。首轮≤0.020即停，重试首个≤0.015即停，否则取最小残差。它并不使用 GT 来筛选；残差小仍可能场景错配。
- 将配准嵌入机器人时应单测传感器去畸变/外参、动态物体剔除、无足够对应的拒绝策略、定位后端融合；记录全链路 p95/p99 与失败回合。本文未验证 ROS、真机行为闭环或 8GB 本地显存可行性。

## 评测与消融

作者报告，非独立复现。3DMatch / 3DLoMatch 分别1279 /1726官方对（8个场景等权 RR，不是所有样本简单平均）；成功判据为基准的 0.2 m RMSE，位姿误差仅成功对子统计。RTX3090、Xeon Silver4314，时间为网络推理与位姿恢复，排除预处理；TTA 计入额外前向和刚性检查。

| 方式 | 3DMatch RR / RRE / RTE | 3DLoMatch RR / RRE / RTE | 时间 ms/对 |
|---|---|---|---|
| REGTR（论文重评） | 91.89% /1.991° /0.061m | 64.92% /3.773° /0.100m | 45 /45 |
| R² 原版 | 95.28% /1.595° /0.056m | 81.63% /2.761° /0.085m | 59 /59 |
| R² 原版 + TTA | 96.41% /1.601° /0.055m | 85.32% /2.799° /0.087m | 169 /388 |

表3 低重叠 RR：去几何耦合52.09%，仅重叠加权坐标73.91%，去中间层监督76.50%，全部81.63%。同一 MNN 改 RANSAC 82.17%（+0.54个百分点）。KITTI（序列0–5/6–7/8–10，5°与2m阈值）554/555=99.8% TR，0.24° RE、7.7 cm TE，不能直接与室内 RR 比较。

## 结论

**共享几何表征的价值主要体现在低重叠下仍能建立可用匹配，而不是所有场景都更快或更准。**

- 再训练首先对照无角度耦合消融；坐标回归损失更低不代表最终 RR 更好。
- 需要低延迟时优先部署单次前向，困难对才选择有限预算 TTA。
- 记录同一权重、点数及计时边界，否则无法公平对比。
- 返姿态、拒绝信号及真实轨迹误差分开验收，刚性残差不是配准成功证书。

## 论文与发布仓评测对比

发布仓另报告再训单次 RR 96.96%/83.89%、TTA97.34%/86.84%，明确不是论文表1 checkpoint。TTA 带来尤其低重叠收益但耗时可达388 ms/对，比单次59 ms 高；应考虑尾延迟。

## 局限与风险

低重叠、重复结构乃至视觉上合理的共同点图都可能产生错误相对姿态；没有重叠的极端条件、动态非刚体、真实在线 SLAM 的回环/漂移、安全拒绝能力尚无相同口径评测。室内结果不能直接外推不同密度和设备。ArXiv v1 原文已读全，无附录；OpenReview 版本入口要求验证/403，代码提到的 Appendix C.4 未另行核读。GitHub MIT，HF 权重存在但未下载校验二进制，权重和数据许可须独立检查。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 从传感标定、深度融合到下游使用，定位点云配准的输入与验收条件。
- [导航纵深路线](../../roadmap/depth-navigation.md)（Stage 1）
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)（Stage 1）

## 参考来源

- [arXiv 原文核读](../../sources/papers/r2_arxiv_2612_37025.md)
- [官方项目页归档](../../sources/sites/r2-project-page.md)
- [官方代码及权重归档](../../sources/repos/r2-registration.md)

## 推荐继续阅读

- [R² 官方交互项目页](https://dengh293.github.io/r2-project-page/)
- [R² 官方中文项目页](https://dengh293.github.io/r2-project-page/zh/)
- [R² 官方中文 README](https://github.com/DengH293/R2/blob/main/README.zh-CN.md)
- [R² 代码仓库](https://github.com/DengH293/R2)
