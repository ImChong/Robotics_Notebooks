---
type: entity
status: complete
project_id: repo-aidajiangtang-superpoint-lightglue-image-stiching
updated: '2026-12-10'
tags:
- repo
- github
summary: AIDajiangtang/Superpoint-LightGlue-Image-Stiching 的仓库级技术解析；记录其基于 OpenCV Stitcher 多态接口与 ONNX Runtime 集成 SuperPoint/LightGlue 的 C++ 实现及局限。
code: https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching
repository_owner: AIDajiangtang
original:
- ../../sources/repos/repo-aidajiangtang-superpoint-lightglue-image-stiching.md
sources:
- ../../sources/repos/repo-aidajiangtang-superpoint-lightglue-image-stiching.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# Superpoint-LightGlue-Image-Stiching 仓库详情 | AIDajiangtang/Superpoint-LightGlue-Image-Stiching

## 一句话定义

`AIDajiangtang/Superpoint-LightGlue-Image-Stiching` 是将深度学习特征点提取模型 SuperPoint 与特征匹配模型 LightGlue 通过 ONNX Runtime 封装为 OpenCV `Feature2D` 与 `FeaturesMatcher` 子类并接入 `cv::Stitcher` 图像拼接流水线的 C++ 示例仓库。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ONNX | Open Neural Network Exchange | 用于跨框架部署 SuperPoint 与 LightGlue 预训练权重的开放模型格式 |
| ORT | ONNX Runtime | 仓库用于加载并执行 `.onnx` 模型推理的 C++ 运行时库（1.15.1） |
| API | Application Programming Interface | OpenCV `cv::Stitcher`、`Feature2D` 与 `FeaturesMatcher` 的多态接口 |
| CUDA | Compute Unified Device Architecture | README 中用于切换 ONNX Runtime GPU 加速推理的 NVIDIA 计算平台 |

## 为什么重要

传统 SIFT/ORB 特征在低纹理、大视角变化或光照差异显著的图像拼接场景下容易出现误匹配或断层。该仓库保留 OpenCV `cv::Stitcher` 后端的相机参数估计、光束平差与图像融合模块，仅以插件化多态方式替换前端的特征检测（`SuperPoint`）与匹配器（`LightGlue`），为工程团队在 C++/C# 桌面端通过 ONNX Runtime 落地深度学习视觉匹配提供了最小可复用模板。

## 核心机制与资料入口

仓库根目录包含核心 C++ 封装、构建配置与分卷模型：

1. **特征提取封装（`superpoint.cpp` / `superpoint.h`）**：`SuperPoint` 继承自 OpenCV `Feature2D`，在 `detectAndCompute`、`detect` 与 `compute` 中将输入图像转为灰度图并归一化（`/ 255.0f`），构造 `[1, 1, H, W]` 张量经 `Ort::Session`（输入名 `image`）推理得到 `keypoints`、`scores` 与 `descriptors`，再回填 OpenCV `KeyPoint` 向量与 `CV_32FC1` 描述子矩阵。
2. **特征匹配封装（`lightglue.cpp` / `lightglue.h`）**：`LightGlue` 继承自 OpenCV `detail::FeaturesMatcher`，利用 ONNX Runtime 对成对图像的归一化关键点与描述子执行推理，输出置信度高于阈值 `matchthresh` 的 `DMatch` 与 `MatchesInfo`，并缓存供外部绘制匹配结果。
3. **拼接管线装配与命令行入口（`cppDemo.cpp` & `CMakeLists.txt`）**：`CMakeLists.txt` 将上述模块编译为动态库 `feature_matcher` 并链接生成 `cppDemo`；`cppDemo.cpp` 解析 `--sp`（SuperPoint 模型）、`--lg`（LightGlue 模型）、`--mthresh`、`--mode`（`panorama` 透视变换或 `scans` 仿射变换）、`--d3`（分块裁剪增密）与 `--output` 参数，调用 `stitcher->setFeaturesFinder(...)`、`stitcher->setFeaturesMatcher(...)` 完成拼接并输出全景图与匹配可视化图。

### 项目流程

```mermaid
flowchart LR
    A["输入图像与命令行参数 (cppDemo.cpp)"] --> B["可选 --d3 分块裁剪"]
    B --> C["SuperPoint::detectAndCompute (ORT 推理 superpoint.onnx)"]
    C --> D["LightGlue 特征匹配 (ORT 推理 lightglue.onnx)"]
    D --> E["cv::Stitcher 相机参数估计与图像融合"]
    E --> F["输出拼接结果与匹配可视化图像"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "cppDemo (main)"
    participant Stitcher as "cv::Stitcher"
    participant SP as "SuperPoint (Feature2D)"
    participant LG as "LightGlue (FeaturesMatcher)"
    participant ORT as "Ort::Session (ONNX Runtime)"

    CLI->>CLI: parseCmdArgs() 解析 --sp / --lg / --mode / --mthresh
    CLI->>SP: makePtr<SuperPoint>(sp)
    CLI->>LG: makePtr<LightGlue>(lh, mode, matchthresh)
    CLI->>Stitcher: setFeaturesFinder(SP) 与 setFeaturesMatcher(LG)
    CLI->>Stitcher: stitch(imgs, pano)
    Stitcher->>SP: detectAndCompute(image, keypoints, descriptors)
    SP->>ORT: Run("image" -> "keypoints", "scores", "descriptors")
    ORT-->>SP: 返回特征点与描述子张量
    Stitcher->>LG: 传入 ImageFeatures 执行成对匹配
    LG->>ORT: 执行 LightGlue ONNX 推理并按 matchthresh 过滤
    ORT-->>LG: 返回匹配索引与得分
    Stitcher-->>CLI: 返回 Stitcher::Status 与拼接结果 pano
    CLI->>LG: features() 与 matchinfo() 绘制匹配连线图
```

图依据：`cppDemo.cpp`、`superpoint.cpp` 与 `lightglue.cpp`。

## 工程实践

- **Windows 工具链与相对路径硬编码**：`CMakeLists.txt` 硬编码了 `./opencv/include`、`../opencv/lib/opencv_world455` 与 `./onnxruntime-win-x64-1.15.1/...` 路径，且 `README.md` 说明仅在 Windows 11 + Visual Studio 2019 + CMake 3.26.4 测试通过，跨平台编译到 Linux 需调整头文件/库查找方式及 `cppDemo.cpp` 中使用的 `std::wstring` 模型路径转换。
- **预训练模型与第三方库解压**：受 GitHub 单文件 25 MB 限制，`Pretrained Models/superpoint_lightglue.zip.001`–`.003` 与 `Thirdparty/` 中的 OpenCV 4.5.5、ONNX Runtime 1.15.1 采用分卷压缩存放，编译运行前需先合并解压并确保 `onnxruntime.dll`、`opencv_world455.dll`、`hdf5.dll`、`zlib.dll` 位于可执行文件同级目录；切换到 GPU 推理需替换为 `onnxruntime-win-x64-gpu-1.15.1` 及对应 CUDA/cuDNN 运行库。
- **对比与参数控制**：仓库在 `SuperPoint::detectAndCompute` 内使用了 `static Ort::Session`，若单进程内切换不同模型路径需留意静态生命周期影响；对比拼接效果时应固定 `--mode`（`panorama` vs `scans`）与 `--mthresh` 阈值。

## 局限

- 本页是对固定提交 `3eca3a5` 的静态代码与文档核对，未在 Windows 或 Linux 环境下实际编译 `cppDemo`、解压模型权重或执行图像拼接测试。
- 仓库根目录未提供 `LICENSE` 文件，且集成的 SuperPoint、LightGlue 权重与 OpenCV/ONNX Runtime 各自受原始许可协议约束，商业化使用前必须独立完成许可审计。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching)
- [核对的 README](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/README.md)
- [cppDemo.cpp](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/cppDemo.cpp)
- [superpoint.cpp](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/superpoint.cpp)
- [CMakeLists.txt](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-aidajiangtang-superpoint-lightglue-image-stiching.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
