---
type: entity
project_id: anyr2v
arxiv: "2611.19830"
code: https://github.com/AnyR2V/AnyR2V
status: complete
updated: 2026-12-30
tags: [paper, tsinghua, sjtu, driving, data, generative-ai, perception]
summary: "路侧相机与激光雷达重建时变场景，将目标车位姿渲染为外观、相对深度和布局条件，联合合成七路车载视频；加入50%生成数据时三种检测器AP提高3.3–3.4百分点。"
original: ../../sources/papers/anyr2v-arxiv-2611-19830.md
sources:
  - ../../sources/papers/anyr2v-arxiv-2611-19830.md
  - ../../sources/repos/anyr2v.md
related:
  - ../methods/generative-data-augmentation.md
  - ../methods/object-detection.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-r2v-lidargen.md
  - ./paper-geniedrive.md
---

# AnyR2V：从路侧感知生成任意车辆的七视角视频

## 一句话定义

把固定路侧传感器观察到的交通场景重建成可按车辆轨迹重投影的四维几何，以几何条件约束生成式视频模型，增加目标车视角的感知训练数据。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| R2V | Roadside-to-Vehicle | 路侧到车载视点 |
| ICP | Iterative Closest Point | 迭代最近点配准 |
| LiDAR | Light Detection and Ranging | 激光测距点云 |
| AP | Average Precision | 检测平均精度 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知距离（低更好） |

## 核心信息

- **论文：** [arXiv:2611.19830v1](https://arxiv.org/abs/2611.19830v1)，2026-11-15，预印本。
- **作者：** Yichen Zhang、Zihan Wang、Hao Chen、Runyi Huang、Ruixue Zong、Jing Wang、Yunong Mao、Lei He、Keqiang Li。
- **机构：** 清华大学、上海交通大学。
- **代码：** [AnyR2V/AnyR2V](https://github.com/AnyR2V/AnyR2V)，Apache-2.0；示例数据及自有模型检查点仍需论文附带的私有下载链接，不能当作公开可下载权重。

## 为什么重要

同一次路侧记录覆盖多车轨迹，生成不同本体视角能增加长尾交通视觉样本。生成像素不等于新增真实独立交通过程，更不是闭环驾驶数据；应按源场景整体留出。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["路侧多相机与 LiDAR"] --> B["静态地图与运动实例"]
    B --> C["配准及时间偏移估计"]
    D["目标车辆轨迹和相机外参"] --> E["七视角条件渲染"]
    C --> E
    E --> F["外观、相对深度、物体布局"]
    F --> G["冻结视频基座与可训练控制分支"]
    G --> H["七路同步车载视频"]
    H --> I["下游目标检测训练"]
```

- 将静态背景和运动实例分开：固定实例几何经五组交错帧和两轮 ICP 修正，前景5cm/背景10cm 体素融合，背景需至少3个不同帧；融合可见路侧相机颜色。
- 对有车载扫描的录制车辆，用静态点到平面、动态点到点鲁棒残差求全局六自由度校正与恒定时钟偏移。对其他车辆按路侧轨迹放置虚拟相机；不是从实际车载图像复制。
- 每个视点29帧、1280×720，三种条件共享时间及位姿。深度条件是逐图相对灰度，不是可直接读出的度量深度。外观、深度和布局分别编码16通道，共48通道填充到184；四个可训练控制块接入冻结28块视频骨干的第1/8/15/22层，采用 rectified flow，35步 UniPC 生成。七视角联合推理，不同目标车辆分别生成。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户与样例档案
    participant C as anyr2v.conditions
    participant D as anyr2v.data
    participant I as anyr2v.infer
    participant M as Cosmos 多视角控制模型
    U->>C: build calibrate render 或直接使用预渲染样例
    C-->>D: 三条件七视角共29帧和 manifest
    U->>I: scripts/infer.sh 启动8进程
    I->>D: load_sample 校验输入
    D-->>I: 条件张量
    I->>M: load_model 载入 EMA
    I->>M: generate 35步且无真实目标前缀
    M-->>I: 解码视频
    I-->>U: 七路 MP4 与 run.json
```

作者仓库固定版本基于 Cosmos-Transfer2.5；推理配置10fps、8卡上下文并行，Ubuntu22.04/Python3.10/PyTorch2.7.1/CUDA12.8。训练脚本检查场景划分与录制车辆监督再调用 Cosmos 训练入口。完整数据、检查点尚未公开取得，无法执行 GPU 复现。

## 实验评测与对比

R2V360：单个信号交叉口89段真实交通记录，71/9/9训练/验证/测试；路侧4针孔+4鱼眼相机+4 LiDAR，车载7相机+1 LiDAR+IMU，合计332,215张图像。原始195,991个框与插值后1,744,624个框不可混作独立人工标注。

| 评估 | 对照 | AnyR2V |
|---|---:|---:|
| 留出真实车载视频 LPIPS（Co-Adapt） | 0.872 | 0.657 |
| FID（Co-Adapt） | 238.8 | 98.7 |
| Mask2Former 语义一致性 | 38.2% | 63.9% |
| 训练场景有效动态像素几何 AbsRel（静态融合） | 0.692 | 0.161 |
| BEVFormer AP（仅真实→追加50%生成） | 44.5 | 47.8 |
| StreamPETR AP | 42.0 | 45.3 |
| CAPE AP | 44.3 | 47.7 |

检测为留出真实数据、六相机/六类目标；追加50%是相对于真实样本数，即混合后仅三分之一为生成，100%追加低于峰值但仍超过基线。生成视频的相对深度通过尺度和偏移对齐后评价，不等于度量 LiDAR 真值。另有相对深度 AbsRel 0.483、δ1 54%；训练场景动态深度有效覆盖89.24%，不把训练集几何评估当测试成绩。

## 工程实践与局限

- 同一交叉口、刚性运动实例假设（行人等非刚性对象受限），其他车辆没有同目标真实车载记录，展示只作定性参考。
- 生成的每辆车独立推理，不能保证不同生成车辆之间物理一致；未经真实道路闭环验证，未给出整套驾驶策略安全/成本收益。
- 复现先执行档案/hash验证与场景分组，再核对同步外参、遮挡和几何误差。8×A100 80GB 是官方验证环境而非轻量端侧模型；权重归档6.07GB、解压9.55GB，实际计算显存远大于单个档案大小。根代码许可不覆盖权重与道路数据。

## 结论

以可重投影的几何约束换取目标视点多样性，并用留出真实检测任务验收增强数据。适合做感知数据扩展，不是驾驶控制器。

## 关联页面

- [生成式数据增强](../methods/generative-data-augmentation.md)
- [目标检测](../methods/object-detection.md)
- 对照道路视频合成带来的检测增益与目标部署场景的感知验收要求。[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [R2V-LiDARGen](./paper-r2v-lidargen.md)：同一研究方向的车载点云生成，评估协议不同。
- [GenieDrive](./paper-geniedrive.md)：占用引导驾驶视频，与路侧跨本体生成不同。
- [具身数据纵深](../../roadmap/depth-embodied-data.md)：Stage 4 数据合成与下游验收。

## 参考来源

- [论文通读](../../sources/papers/anyr2v-arxiv-2611-19830.md)
- [官方代码核查](../../sources/repos/anyr2v.md)

## 推荐继续阅读

- [论文 PDF](https://arxiv.org/pdf/2611.19830v1)
- [官方条件构建文档](https://github.com/AnyR2V/AnyR2V/blob/main/docs/conditions.md)
