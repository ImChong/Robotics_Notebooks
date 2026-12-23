---
type: entity
status: complete
updated: 2026-12-23
project_id: ttt-drive
arxiv: "2612.04347"
project: https://aim-uofa.github.io/TTT-Drive/
code: https://github.com/aim-uofa/TTT-Drive
summary: "TTT-Drive 以同刻多相机融合和跨时刻快权重记忆组织动态高斯重建，避免整段视频的全局时空注意力。"
tags: [zju, monash, ntu, perception, real2sim]
original:
  - ../../sources/papers/ttt-drive-arxiv-2612-04347.md
sources:
  - ../../sources/papers/ttt-drive-arxiv-2612-04347.md
  - ../../sources/sites/ttt-drive.md
  - ../../sources/repos/ttt-drive.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# TTT-Drive：以测试时场景记忆重建动态街景（Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction）

## 一句话定义

对同步车载多相机图像先在同一时刻融合，再更新本片段的快权重记忆，通过静态和运动高斯生成目标视图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| TTT | Test-Time Training | 此处指在测试时用输入片段更新场景记忆快权重。 |
| 3DGS | 3D Gaussian Splatting | 用三维高斯表达并渲染场景。 |
| PSNR | Peak Signal-to-Noise Ratio | 目标视图重建的像素误差指标。 |
| SSIM | Structural Similarity Index Measure | 衡量目标视图与真值图像的结构相似度，越高越好。 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知图像差异，越低越好。 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | arXiv:2612.04347v1，2026-12-02 |
| 作者 | Duochao Shi、Weijie Wang、Donny Y. Chen、Huanyi Zheng、Jia-Wang Bian、Bohan Zhuang、Hao Chen、Chunhua Shen |
| 机构 | 浙江大学 CAD&CG 国家重点实验室、莫纳什大学、南洋理工大学 |
| 产物 | 论文、项目演示与官方发布仓。截至 2026-12-23，代码和检查点待发布。 |

## 为什么重要

直接对长片段全部相机 token 做全局注意力，输入越长，代价越难控；只用局部窗口又容易忘掉早先几何。TTT-Drive 把同刻多视角互证与跨刻记忆更新分离，为动态城市场景回放、多相机重建给出不同的计算折中。

## 核心原理与方法

1. **同刻融合。** 按时间戳分组，把源图像颜色与标定得到的世界坐标射线编码成 patch token。同一时刻的多相机 token 做残差自注意力，交换几何与外观证据。
2. **全片段写入。** 各时间组串成源序列。每个 TTT 层从自己的可学习初值出发，用所有源 token 的键、值和学习到的写入率汇总关联损失的负梯度，做五步 Newton–Schulz 归一化并恢复各快权重矩阵的初始列范数。整段输入在每层产生一次更新，属于一次可微前向过程。固定相机数和 token 分辨率时，显式注意力与记忆构建的序列开销随时间步线性增长。
3. **读出并传播。** 源相机射线查询读取适配后的记忆，解码成与源时间、相机和像素对应的高斯。查询和留出的目标 RGB 均不参加写入。按对象轨迹、图像内支持区域和世界坐标速度划分高斯。渲染时保留全部静态高斯，只从目标时间全局最近的两个源时间戳选取动态高斯，以速度乘时间差平移中心，沿用其外观、透明度、尺度和朝向。
4. **训练监督。** 提高动态区域的光度与深度残差权重，加上动态区域重建、同一相机内的跨帧运动对齐和动态高斯透明度下限，减少拖影与运动目标被稀疏化的情况。

```mermaid
flowchart LR
  A["同步图像、标定与时间戳"] --> B["射线与 RGB 编码、同刻多视角融合"]
  B --> C["每层汇总完整源序列并写入快权重"]
  C --> D["读取适配后的记忆并解码逐像素高斯"]
  Q["源相机射线查询"] --> D
  D --> F["按对象支持区域与速度划分高斯"]
  G["标注或外部估计的对象运动线索"] --> F
  F --> E["静态高斯"]
  F --> H["选取最近两个源时间戳并平移动态高斯"]
  T["目标时间与相机位姿"] --> H
  T --> I["合成目标时刻的新视角"]
  H --> I
  E --> I
```

## 源码运行时序图

**不适用（截至 2026-12-23）**。官方仓库仅发布 README、MIT 许可证和展示资产，代码与检查点都在发布待办。方法图依据论文图 2 与附录算法 1。文件清单和发布状态见[官方仓库核查](../../sources/repos/ttt-drive.md)。

## 工程实践

GT Cues 使用数据集对象标注。最终的 Estimated Cues 使用 YOLO11x 检测框与双向 RAFT 光流对应，结合重建点和标定相机做重投影以求实例三维平移，再按时间差得到速度。SAM2 细分掩膜和 YOLO + BoT-SORT 是附录表 A 的对照配置。三个评测数据集由各自的发布方提供，项目未公开其预处理产物或评测清单。

## 评测与对比

- **主协议。** nuScenes 标准训练与验证划分为 700/150 段，转换到 10 Hz 后从三台前视相机每 0.5 秒取一次源帧，图像分辨率为 288×512。2/4/8/16 秒对应 12/24/48/96 张源图像，窗口内其余时间戳用于评测。表 3 另固定 16 秒及目标视图，只改变源视图密度。
- **基线与指标。** AnySplat、DepthSplat、MVSplat、Long-LRM、tttLRM、STORM 和 DGGT 使用官方代码与权重，在单张 A100 80 GB 下比较。报告整帧与动态区域的 PSNR、SSIM、LPIPS。动态评测区域取数据集中标注速度大于 0.5 m/s 的框的并集，渲染后才使用。16 秒 Estimated Cues、GT Cues、DGGT 的动态区域 PSNR 分别为 18.77、20.30、16.68 dB，LPIPS 分别为 0.322、0.251、0.419。四个基线在此档显存不足。
- **跨数据集。** Waymo 与 Argoverse 2 使用 nuScenes 训练的模型，按 2 秒、12 源视图测试，无目标域微调。STORM 使用 Waymo 训练的检查点。Waymo 的 Estimated Cues 在六项指标上领先，Argoverse 2 则由 GT Cues 取得最佳动态区域指标。
- **消融与开销。** 表 6 在 16 秒移除场景记忆后，整帧 PSNR 从 24.63 降至 21.13 dB。附录表 B 在 8 秒、48 源视图报告每张输出图耗时，GT Cues 为 20.6 ms，计入运动线索构建的 RAFT Estimated Cues 为 37.9 ms，DGGT 为 120.7 ms（未计离线天空掩膜）。

## 局限与风险

- 小目标、部分遮挡和粗框定位误差会导致背景混入运动物体或边缘模糊。动态传播采用近邻时刻与短时平移近似，未估计转动。
- 主协议允许用完整源片段重建留出时刻。附录 C 的长片段演示以分块软重置抑制状态漂移，表格评测并未使用该配置。因果前缀的重建质量和逐帧端到端时延仍需独立测量。
- 图像指标覆盖外观保真度。闭环交通交互、碰撞几何与物理属性须分别验收。可运行实现及权重尚未发布，目前无法核对源码调用或复跑论文结果。

## 结论

对固定相机配置，场景记忆构建随时间步线性增长；动态线索质量仍限制最终重建。

- 用 2–16 秒规范测不同重建范围，并另做固定范围加密视角对照。
- 将动态与整帧指标分别汇报，避免静态背景掩盖运动误差。
- 复现时区分标注条件与实际估计条件，纳入外部模块耗时和失效统计。
- 若目标是实时部署，另测因果前缀和逐帧时延；渲染质量不能替代交互或驾驶验收。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：同刻多视图提供几何信息，跨刻记忆处理长上下文。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：可作为几何和外观资产入口，碰撞和动力学仍需另行验收。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)：归入第三层多相机动态三维重建与外部运动线索消费，区分视觉渲染指标与下游可碰撞/闭环驾驶输入。
- [Real2Sim 纵深路线 Stage 1](../../roadmap/depth-real2sim.md#stage-1-几何与外观重建接触动力学-vs-光真实感) 提供几何与外观重建的上下游背景。

## 推荐继续阅读

- [作者项目页与定性视频](https://aim-uofa.github.io/TTT-Drive/)；数据协议优先对照[论文 v1 第 4 节](https://arxiv.org/html/2612.04347v1)。

## 参考来源

- [论文 v1 归档](../../sources/papers/ttt-drive-arxiv-2612-04347.md)
- [官方项目页归档](../../sources/sites/ttt-drive.md)
- [官方仓库发布状态](../../sources/repos/ttt-drive.md)
