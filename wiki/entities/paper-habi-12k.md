---
type: entity
project_id: habi-12k
arxiv: "2611.37118"
project: https://sibo2rr.github.io/HABI-12K/
code: https://github.com/Inception3D/HABI-12K
status: complete
updated: 2026-12-07
tags: [paper, dataset, 3d, vision, westlake]
institutions: [westlake]
summary: "提供合成室内连续相机轨迹的全景 RGB、米制射线深度、世界坐标法线和位姿，用于重建与新视角合成评测。"
original:
  - ../../sources/papers/habi_12k_arxiv_2611_37118.md
sources:
  - ../../sources/papers/habi_12k_arxiv_2611_37118.md
  - ../../sources/sites/habi-12k.md
  - ../../sources/repos/habi-12k.md
  - ../../sources/datasets/habi-12k.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
---

# HABI-12K：合成室内世界数据集 | HABI-12K: A Synthetic Indoor World Dataset

## 一句话定义

HABI-12K 把合成室内连续相机轨迹做成可重新采样视角的全景数据，用同一帧的米制深度和真值位姿监督视觉几何。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red, Green, Blue | 路径追踪生成的彩色全景 |
| FOV | Field of View | 从全景重新投影时可选择的视场 |
| NVS | Novel View Synthesis | 给定上下文视图后合成新视角 |
| ATE | Absolute Trajectory Error | 衡量相机轨迹相对真值的偏差 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 西湖大学（Westlake University）Inception3D Lab |
| 论文 | arXiv:2611.37118v1，2026-11-27 |
| 规模 | 12,081 场景，15 大类 / 75 小类，2,158,764 张全景（2048 × 1024） |
| 模态 | 全景 RGB、沿射线米制深度、世界坐标着色法线、渲染相机位姿 |
| 许可证 | 代码 Apache-2.0；数据 CC BY-NC 4.0 |
| 重定向就绪度 | 纯视觉全景与几何真值，不含机器人形态、关节动力学或可碰撞物理资产；不直接提供物理可行或可部署的策略输入 |
| 标注 | 米制射线距离、世界坐标着色法线、渲染相机位姿 |
| 用途 | 相机估计、深度预测、新视角合成 |

## 为什么重要

酒店、交通设施、商店等商用与公共空间占 6,907 个场景。全景能在同一相机位置生成多方向和不同 FOV 的透视图，无需为各方向重渲染；但改变视线方向不会增加相机平移基线。与只对单张图给深度的资料相比，这类连续轨迹能直接讨论视图重叠与视差取舍。

## 主要技术路线（核心机制）

原有室内资产转入 Blender；对局部房间配对门口并验证连通，对完整场景跳过拼装。相机路径同时优化可通行区域和有用内容覆盖；场景预览找曝光与深度缺口，场景智能体提局部修复、策略智能体更改共用规则，修复后以同一规则重新渲染与验收。保留对齐的全景模态与渲染真值。

```mermaid
flowchart LR
    A["3ds Max、Unity 等场景资产"] --> B["统一 Blender 几何、材质与尺度"]
    B --> C["需要时拼装房间并检验连通"]
    C --> D["规划相机轨迹和视线"]
    D --> E["渲染预览与全景标注"]
    E --> F{"逐帧审计 RGB 和深度"}
    F -->|局部缺陷| G["按诊断修光照或重规划"]
    G --> D
    F -->|通过| H["发布对齐模态与留出评测场景"]
```

## 源码运行时序图

公开仓库提供的是打包数据的读取与校验。下图对应 `python -m habi12k validate <scene>`，不是论文场景生产代码。

```mermaid
sequenceDiagram
    participant U as python -m habi12k validate
    participant M as habi12k.__main__.main
    participant S as Scene
    participant D as HDF5 或旧 EXR 与 PyAV
    U->>M: 输入本地场景目录
    M->>S: 读 transforms.json 并检查帧索引
    M->>S: 调用 validate 和 iter_frames
    loop 每一帧
        S->>D: 读取深度与双视频帧
        D-->>S: 对齐模态和像素
        S->>S: 检查尺寸位姿、掩码并组帧
    end
    S-->>M: 返回通过或首个错误
```

## 评测与对比

- HABI-Bench 用 117 个留出场景评测 9 个几何模型和 9 个新视角合成模型，视图经真值共视性筛选，同任务复用相同输入列表。
- 多视图几何中，增加上下文改善所有受测模型在固定锚视图上的深度，但大多数模型的全视图集合误差可能随评估范围扩大而上升；两种比较问题不同。
- 表 5 在 16 张上下文图像且提供真值相机内参与位姿时，ReSplat 为 27.40 dB PSNR；同表 RGB-only 组不能直接用它作为相同输入条件的对照。
- §4 中深度重投影相对误差的中位数为 0.06%，只针对通过一致性检查的点，不是实拍传感器准确率。

## 结论

这是一套可核对几何真值和视图预算的合成视觉数据，而非已验证物性的室内仿真资产包。

- 做深度训练时保留场景级划分、尺度和有效像素掩码。
- 考察增加上下文的价值时，固定测量锚视图，并单独报告扩展视图的表现。
- 做新视角合成时，记录是否提供真值相机和上下文图像数量。
- 做机器人交互时，另验碰撞、关节、动力学和现实迁移，不以路径可走或渲染指标替代。

## 工程实践

`depth.h5` 的深度是沿射线的米制距离，投影成透视相机 Z 深度需按射线方向转换。读取相机使用 `camera_to_world_cv_m`，OpenCV 轴为右、下、前。视频容器按 30 fps 播放，轨迹实际采样为 2 Hz；运动估计读取逐帧时间戳。法线来自着色并有视频编码损失，不当成碰撞网格几何法线。

## 局限与风险

- “规模最大”不能脱离对照口径：论文也列出场景/帧计数口径不同的资源，本文只沿用可核对的场景与全景数量。
- 数据文件需接受 Hugging Face 条款，官方 GitHub README 标记全量四模态发布完成，但本次只确认公开目录，未下载核验全量数据。
- 代码 Apache-2.0；数据 CC BY-NC 4.0。当前公开代码支持加载与验证，未查到完整的场景生产管线。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：对不同相机视图预算复核几何、尺度和新视角表现。
- [机器人视觉感知](../methods/robot-visual-perception.md)：把米制深度与位姿用于感知监督，而不是将合成数据误作真机观测。

## 参考来源

- [论文归档](../../sources/papers/habi_12k_arxiv_2611_37118.md)
- [项目页归档](../../sources/sites/habi-12k.md)
- [读取器源码归档](../../sources/repos/habi-12k.md)
- [数据集归档](../../sources/datasets/habi-12k.md)

## 推荐继续阅读

- [作者项目页：全景与多模态预览](https://sibo2rr.github.io/HABI-12K/)
