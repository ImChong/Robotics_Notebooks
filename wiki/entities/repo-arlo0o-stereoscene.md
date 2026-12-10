---
type: entity
status: complete
project_id: repo-arlo0o-stereoscene
updated: '2026-12-10'
tags:
- repo
- github
summary: Arlo0o/StereoScene 的独立仓库级详情；IJCAI 2024 面向 3D 语义场景补全的双目几何与 BEV 交互框架（BRGScene）官方实现。
code: https://github.com/Arlo0o/StereoScene
repository_owner: Arlo0o
original:
- ../../sources/repos/repo-arlo0o-stereoscene.md
sources:
- ../../sources/repos/repo-arlo0o-stereoscene.md
related:
- ../methods/trajectory-optimization.md
- ../methods/model-predictive-control.md
---

# StereoScene 仓库详情 | Arlo0o/StereoScene

## 一句话定义

`Arlo0o/StereoScene` 是 IJCAI 2024 论文《Bridging Stereo Geometry and BEV Representation with Reliable Mutual Interaction for Semantic Scene Completion》的官方 PyTorch 实现，通过将双目几何匹配与鸟瞰图（BEV）表征在稠密 3D 体素空间交互聚合来实现 3D 语义场景补全（SSC）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SSC | Semantic Scene Completion | 从有限视觉观测推断稠密 3D 体素占用与语义的任务 |
| BEV | Bird's-Eye View | 用于补全遮挡区域全局语义上下文的鸟瞰图特征表征 |
| MIE | Mutual Interactive Ensemble | 聚合双目几何体与 BEV 体特征的双向交互集成模块 |
| FPN | Feature Pyramid Network | `SECONDFPN` 用于多尺度图像特征融合的颈部网络 |

## 为什么重要

纯视觉 3D 语义场景补全同时面临深度几何歧义与被遮挡区域语义缺失两大难题。StereoScene（框架名 BRGScene）在 MMDetection3D 插件体系内将双目几何匹配与 LSS/BEV 体素提升结合，并引入置信度重加权的双向可靠交互（BRI）与双体集成（DVE）模块，为自动驾驶与移动机器人三维占据栅格感知提供了可复现的模型与可视化基准。

## 核心机制与资料入口

仓库以 `projects/mmdet3d_plugin/` 扩展 `mmdetection3d`（v0.17.1），核心入口与结构如下：

1. **配置驱动模型装配**：`projects/configs/occupancy/semantickitti/stereoscene.py` 定义 SemanticKITTI 20 类语义体素网格（范围 `[0, -25.6, -2, 51.2, 25.6, 4.4]`，分辨率 `256x256x32`），装配 `CustomEfficientNet`（EfficientNet-B7 主干）、`SECONDFPN` 颈部网络、`ViewTransformerLiftSplatShootVoxel` 视角变换以及 `CustomResNet3D` 与占据预测头。
2. **双目几何与 BEV 交互**：`projects/mmdet3d_plugin/occupancy/` 下包含 `bevdepth_occupancy.py`、`bevocc_kitti.py` 等检测器实现，结合 `image2bev/` 视图变换与 `dense_heads/` 体素头完成特征提取、几何/BEV 交互与 `SSCMetrics` 评测。
3. **数据准备与训练脚本**：`bash process_kitti.sh` 负责生成体素标签；`tools/train.py`（或 `run.sh` 封装的 `tools/dist_train.sh`）解析配置、导入 `projects/mmdet3d_plugin/` 插件并构建数据集与模型；`tools/test.py`、`tools/save_vis.py` 与 `tools/visualization.py` 支持评估与 Mayavi 3D 可视化。

### 项目流程

```mermaid
flowchart LR
    A["双目 RGB 图像与标定数据 (SemanticKITTI)"] --> B["数据预处理与体素标签 (process_kitti.sh)"]
    B --> C["图像主干与 FPN (EfficientNet-B7 + SECONDFPN)"]
    C --> D["立体几何体与 BEV 体特征构造 (LSS Voxel)"]
    D --> E["双向交互与双体集成 (MIE: BRI + DVE)"]
    E --> F["3D 语义体素占用预测与 SSCMetrics 评估"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Shell as "run.sh / python tools/train.py"
    participant Cfg as "mmcv.Config (stereoscene.py)"
    participant Data as "SemanticKITTI 数据集构建"
    participant Model as "BEVDepthOccupancy / bevocc_kitti"
    participant Eval as "SSCMetrics"

    Shell->>Cfg: "加载配置并动态导入 projects/mmdet3d_plugin"
    Shell->>Data: "build_dataset() 构造双目图像与稀疏 LiDAR 标签流"
    Shell->>Model: "build_model() 初始化主干、视角变换与 3D 占据头"
    loop "训练与验证周期"
        Model->>Model: "extract_img_feat() 提取双目特征并投影至 3D 体素"
        Model->>Model: "执行几何-BEV 交互聚合与体素语义损失计算"
        Model->>Eval: "计算验证集语义补全指标"
    end
```

> 图依据：`run.sh`、`tools/train.py`、`projects/configs/occupancy/semantickitti/stereoscene.py` 与 `projects/mmdet3d_plugin/occupancy/detectors/bevocc_kitti.py`。

## 工程实践

- **严格锁定历史依赖版本**：README 强调需 `python=3.7`（`open3d-python` 高版本易报错）、PyTorch 1.10.1（CUDA 11.3）、`mmcv-full==1.4.0`、`mmdet==2.14.0`、`mmsegmentation==0.14.1`、`mmdetection3d==v0.17.1` 及 `setuptools==59.5.0`。
- **外部资产依赖**：运行前需自行从 KITTI Odometry 与 SemanticKITTI 官网下载彩色图像、标定、Velodyne 点云及标签，并将作者 Google Drive 发布的预训练权重放入 `/pretrain`（`pretrain_stereoscene.pth` 与 EfficientNet-B7 权重）。
- **开源许可**：仓库根目录 `LICENSE` 与 README 均明确采用 Apache-2.0 协议。

## 局限

本文档仅在固定提交 `3ffdd3f` 完成源码结构、配置与脚本入口的静态核对，未搭建 Python 3.7 / MMDet3D 环境执行训练、单卡或多卡评估，也未校验外部预训练权重链接的有效性；离线 SemanticKITTI 指标不能直接等同于实车闭环规划性能。

## 关联页面

- [trajectory-optimization](../methods/trajectory-optimization.md)
- [model-predictive-control](../methods/model-predictive-control.md)

## 参考来源

- [上游 GitHub](https://github.com/Arlo0o/StereoScene)
- [核对的 README](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/README.md)
- [SemanticKITTI 配置文件](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/projects/configs/occupancy/semantickitti/stereoscene.py)
- [训练入口脚本](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/tools/train.py)
- [多卡启动脚本](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/run.sh)
- [档案与版本信息](../../sources/repos/repo-arlo0o-stereoscene.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
