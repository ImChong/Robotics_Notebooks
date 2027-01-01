# Memor: Scaling Flexible Memory Decoding for Spatial Intelligence

- **原文：** https://arxiv.org/abs/2612.38632
- **全文：** https://facebookresearch.github.io/memor/assets/memor_paper.pdf （21 页，2026-12-23 arXiv，官方 PDF）
- **作者：** Nikhil Keetha、Yuchen Zhang（共同负责人）、Johannes Schönberger、Duncan Zauss、Manuel Lopez-Antequera 等 24 人，Meta、卡内基梅隆大学。
- **项目页：** https://facebookresearch.github.io/memor/
- **补充材料：** https://facebookresearch.github.io/memor/supplement/index.html
- **核对范围：** PDF 摘要、正文 §1–7、图 1–10、表 1–10、作者贡献；下载补充 A–N 及 SMERF 专页，核读技术叙述和关键实测表、限制及评测协议；未逐行复算所有交互式分数据集表、未观看全部视频。
- **通读：** 已完成

## 原文和补充材料证据

- [A 训练](https://facebookresearch.github.io/memor/supplement/pretraining-recipe.html)、[B 数据](https://facebookresearch.github.io/memor/supplement/data-overview.html)：约 8.32M 场景、365M 以上独立图像；训练累计看过 3.62B 图像（重复采样）、2.4T token、54.5K GB300 GPU-h；公开数据是聚合说明，不是全部训练语料。
- [C 消融](https://facebookresearch.github.io/memor/supplement/modeling-ablations.html)、[D 架构](https://facebookresearch.github.io/memor/supplement/architecture-comparisons.html)、[E scaling](https://facebookresearch.github.io/memor/supplement/scaling-studies.html)：在同一预算下 1B 模型看过 52.4M 图（VGGT-Ω init 43.7M，MapAnything 39.0M）；但等数据/等算力的最强位姿 AUC 并不都是 Memor。6B 取舍较 12B：后者耗时约 2.1 倍，轨迹误差降约 10%。DINO 初始化也是重要因素。
- [F 基准](https://facebookresearch.github.io/memor/supplement/benchmark-breakdowns.html)、[G 在线记忆](https://facebookresearch.github.io/memor/supplement/online-memory.html)、[H 坐标](https://facebookresearch.github.io/memor/supplement/learned-world-frame.html)：TDX 23 数据集 194,127 样本，2–128 视图；长上下文 27 数据集最高 2048 视图。ATE 为相似变换后归一化误差，AUC 为 5/15/30 阈值均值，不等于米制定位精度，失败计入最差分。更严格的 AUC@1 下 COLMAP 仍领先。因果追加旧 token 不变，重解码旧位姿可以利用重访证据；KV 缓存限额不代表记忆容量固定。
- [I 跟踪](https://facebookresearch.github.io/memor/supplement/tracking.html)、[J grounding](https://facebookresearch.github.io/memor/supplement/language-grounding.html)：WorldTrack APD 和 EPE 在中位数尺度对齐后评估；ScanRefer 直接盒、仅图像测试且评测时 Sim(3) 对齐，给观察者相机的无排名行不可与未给观测者相机直接比。
- [K 导航](https://facebookresearch.github.io/memor/supplement/robot-navigation.html)：导航头 0.9B、1565 H200 GPU-h，16 个 0.5 s 间隔的 SE(3) 路点（8 秒）；历史时间戳、模型估计的速度和目标条件，10 次 Euler 流积分；里程计/仿真本体位姿用于尺度拟合。PointBench MPPI 闭环仿真，240 室内/225 室外；10 Hz 是模拟时间，H200 两回合 1455 个 warm plan 墙钟中位数全周期 1.41s、解码 161ms。TartanDrive 2.0 是记录场景代价图开环，非道路实车部署。
- [L 新视图](https://facebookresearch.github.io/memor/supplement/view-synthesis.html)：回归像素模型与生成式 flow 的真实性/像素准确性权衡；未可见细节可幻觉，不等于物理世界预测。
- [M 局限](https://facebookresearch.github.io/memor/supplement/limitations.html)、[N 相关工作](https://facebookresearch.github.io/memor/supplement/extended-related-work.html)：未验证操作、未来动力学或开放问答；长序列线性增长，超 token 限额、快运动及遮挡失败，真实尺度导航依赖额外里程计。
- [SMERF 房间导航](https://facebookresearch.github.io/memor/supplement/smerf.html)：从静态捕获重建、渲染视角、地图障碍筛选、最短路径/回退，模拟人在 4 套房间中全局规划 48/48、只给终点 23/24，回退步占 17%/29%。并非无其他模块的真实机器人。
- [机场项目演示](https://facebookresearch.github.io/memor/)：205 帧、34 秒（SA-V sav_012533），同一记忆重建、跟踪三位旅客、定位标牌、串联 6 段计划与渲染视角重新规划。不是有人形或移动机器人执行回程的实机证据。

原始模型指标根据正文表 3–10；代码释放状态另见[官方仓库归档](../repos/memor.md)。

## 对 Wiki 的映射

- [Memor](../../wiki/entities/paper-memor.md)
