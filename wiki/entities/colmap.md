---
type: entity
project_id: colmap
project: https://github.com/colmap/colmap
code: https://github.com/colmap/colmap
tags: [robotics, 3d-vision, optimization, reconstruction]
status: complete
updated: 2026-11-29
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/gauss-newton.md
  - ./visloc-rs.md
  - ../../roadmap/depth-real2sim.md
sources:
  - ../../sources/repos/vision3d_colmap_20261108.md
original:
  - ../../sources/repos/vision3d_colmap_20261108.md
summary: "COLMAP 将特征提取、匹配与几何验证、增量式 SfM 相机注册/三角化/束调和基于 MVS 的深度融合/网格恢复串接为三维重建流水线。"
---

# COLMAP：图像三维重建工具链 / Structure-from-Motion and Multi-View Stereo

## 一句话定义

COLMAP 将特征提取、匹配与几何验证、增量式 SfM 相机注册/三角化/束调和基于 MVS 的深度融合/网格恢复串接为三维重建流水线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SfM | Structure from Motion | 恢复相机位姿和稀疏三维点 |
| MVS | Multi-View Stereo | 基于多视图恢复稠密深度、法线 |
| SIFT | Scale-Invariant Feature Transform | 局部特征检测与描述 |
| BA | Bundle Adjustment | 联合优化三维点与相机参数 |
| EXIF | Exchangeable Image File Format | 相机内参的可能初值来源 |
| PLY | Polygon File Format | 稠密点云的常见输出格式 |

## 为什么重要

COLMAP 不依赖神经网络权重作为前提，是离线图像三维重建工具箱。SfM 的稀疏相机/点云结果经 MVS 转为稠密点云或网格；3D Gaussian Splatting 和许多 NeRF 实验会复用其相机估计、图像去畸变和 SfM 点作为下游输入。它不是默认的实时机器人 odometry。

## 核心原理与方法

1. **相机与观测**：照片读取时可从 EXIF 获取焦距初值，也可输入手工标定内参；相同物理相机、焦距和分辨率的图像可共享 camera model，rig/frame 描述多相机同步采集。
2. **特征与匹配**：默认 SIFT，也支持可选的学习特征；匹配方式可选 exhaustive、sequential、vocabulary tree、spatial、transitive；几何验证剔除错误像素匹配。
3. **增量式 SfM**：从初始图像对建立场景，不断注册新图像、三角化稀疏点并进行局部/全局 BA；未注册图像可能需要提高匹配覆盖或改变初始化图像对。
4. **稠密 MVS**：稀疏模型先去畸变，再运行 PatchMatch stereo 获取深度与法线，融合成 `fused.ply`，再按需生成网格；Poisson 读融合点云，Delaunay 的 CLI 示例读取稠密工作区。
5. **关键输出**：新版稀疏路径中的 `rigs.bin`、`cameras.bin`、`frames.bin`、`images.bin`、`points3D.bin`；数据库 `database.db` 为 SQLite。

## 流程总览（官方算法步骤）

```mermaid
flowchart TD
    IM["输入重叠照片和相机内参/EXIF"] --> FE["feature_extractor 提取关键点"]
    FE --> MATCH["feature matcher 与几何验证"]
    MATCH --> MAP["mapper 增量注册相机、三角化、BA"]
    MATCH --> GLOBAL["global_mapper：具备可靠焦距先验时的备选"]
    GLOBAL --> SPARSE
    MAP --> SPARSE["稀疏点云和相机外参"]
    SPARSE --> UN["image_undistorter"]
    UN --> MVS["patch_match_stereo：深度和法线"]
    MVS --> FUSE["stereo_fusion：fused.ply"]
    FUSE --> MESH["poisson_mesher 可选网格化"]
```

## 源码运行时序图

**核对版本：** [4.2.1](https://github.com/colmap/colmap/releases/tag/4.2.1)（`bd1fcf6`）。时序是分步 CLI 的实际入口；下方实测使用等价 Python 接口完成稀疏阶段，未编译 CLI 或实跑稠密阶段。

```mermaid
sequenceDiagram
    autonumber
    participant User as CLI / shell
    participant Main as src/colmap/exe/colmap.cc
    participant FE as RunFeatureExtractor
    participant Match as RunExhaustiveMatcher
    participant Map as RunMapper
    participant Und as RunImageUndistorter
    participant Stereo as RunPatchMatchStereo
    participant Fusion as RunStereoFuser
    User->>Main: colmap feature_extractor
    Main->>FE: 从图像提取特征写入 database.db
    User->>Main: colmap exhaustive_matcher
    Main->>Match: 读取 database.db，几何验证后写回
    User->>Main: colmap mapper
    Main->>Map: 读取图像与 database.db，注册与束调整
    Map-->>User: sparse/0 (相机和点)
    User->>Main: colmap image_undistorter
    Main->>Und: 生成 dense 工作区
    User->>Main: colmap patch_match_stereo
    Main->>Stereo: 密集立体深度与法线
    User->>Main: colmap stereo_fusion
    Main->>Fusion: 输出 fused.ply
```

## 实验与评测

**实际跑通（CPU，PyCOLMAP 4.2.1）：** 官方 Python 示例所用的 Strecha Fountain 11 张图全部注册到同一分量；55 对通过几何验证，得到 14,122 个三维点，平均重投影误差 0.427 px。已从磁盘重新加载五个二进制文件并验证各相机中心经外参映射到相机原点。测试设置见[来源归档](../../sources/repos/vision3d_colmap_20261108.md)。此处像素误差是稀疏模型内的拟合残差，不是绝对尺度、真值位姿或稠密表面精度。

官方文档把 COLMAP 定义为重建工具，而不是一个不变的 accuracy 指标。影响结果的因素包括：照片间纹理、视差、多视图覆盖、相机内参初值、特征匹配图、动态对象、BA 收敛与 MVS 计算资源。官方 tutorial 建议每个物体由至少约 3 张有重叠的图像观测，并避免仅原地旋转采集；这是采集建议，不是误差性能。

## 结论

对于机器人视觉数据，先验收注册率、匹配连通性和重投影残差，再决定是否运行 MVS 或将相机与稀疏点交给 3DGS。若用于 Real2Sim，另外检查米制尺度、仿真坐标和碰撞代理。

## 工程实践

- **开源与入口**：项目代码采用 BSD-3-Clause，依赖按各自许可证；有 GUI、CLI 与 PyCOLMAP，[官方源码和复现设置归档](../../sources/repos/vision3d_colmap_20261108.md) 汇总了固定版本入口。经典 CPU SIFT → 稀疏 SfM 路径无需模型权重。稠密 PatchMatch 是独立 GPU 阶段，按安装方式核对编译后端与显存。
- **稀疏链优先**：顺序图像可用 `sequential_matcher`，小型无序图集可先用 `exhaustive_matcher`。CLI 无 GPU 时分别设置 `--FeatureExtraction.use_gpu 0` 和 `--FeatureMatching.use_gpu 0`；用 `model_analyzer` 查看分量、注册图像和轨迹，再用 `model_converter` 导出文本。多分量时先看最大分量是否覆盖目标资产，不假定 `sparse/0` 一定最好。
- **坐标与尺度**：`images.txt` 按 `(QW,QX,QY,QZ)` 存 Hamilton 四元数，外参为世界到相机，即 $x_c=R x_w+t$，相机中心为 $-R^\top t$；相机局部轴为右、下、前。导入 ROS 2、仿真或其他渲染框架时，先核对目标接口需要的变换方向，并用已知三维点投影复查。无米制约束的普通单目重建尺度不确定，可用已知距离、带米制标定的基线或外部位姿对齐。
- **稀疏模型交接**：现代输出有 `rigs`、`cameras`、`frames`、`images`、`points3D` 五类文件；较老模型可无 `rigs` 与 `frames`。同目录同时放二进制和文本时 COLMAP 优先读二进制；`*_id` 不保证连续，不要直接用 ID 当数组下标。新版 rigs/frames 和旧三文件读入格式需按下游工具核对。

## 局限与风险

失败包括少纹理/重复纹理、曝光变化、纯旋转导致三角化几何退化、错误畸变模型、内参固定错、MVS 显存不足。匹配全部图像随 N 约二次增长，不适合上万图无筛选。SfM 是离线渐进重建，不保证随传感器时钟在线同步处理；把 COLMAP 生成的相机位姿用于 3DGS 训练时必须保留坐标变换约定。

## 关联页面

- [视觉三维重建流程](../methods/visual-3d-reconstruction.md) — 区分经典多视图几何、在线定位和学习式重建。
- [Real2Sim Stage 1](../../roadmap/depth-real2sim.md) — 先重建视觉几何，再补米制对齐与可碰撞资产。
- [visloc-rs](./visloc-rs.md) — Rust 重建路径及 COLMAP 格式交接。

- [Gauss-Newton（高斯-牛顿法）](../methods/gauss-newton.md) — 束调整将重投影误差写成非线性最小二乘，可沿雅可比线性化理解局部求解。
- [Levenberg-Marquardt（LM 阻尼最小二乘）](../methods/levenberg-marquardt.md) — 阻尼最小二乘有助于理解 BA 的初值与收敛问题，但不能代替特征匹配和几何验证。

- [Kalibr](./kalibr.md)
- [LVI-SAM](./paper-lvi-sam.md)

## 参考来源

- [原作者代码与教程来源归档](../../sources/repos/vision3d_colmap_20261108.md)
- [官方代码和技术文档](https://github.com/colmap/colmap)

## 推荐继续阅读

- [官方输出格式：位姿和点轨迹](https://colmap.github.io/format.html)
- [官方命令行用法](https://colmap.github.io/cli.html)
