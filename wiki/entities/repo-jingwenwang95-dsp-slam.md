---
type: entity
status: complete
project_id: repo-jingwenwang95-dsp-slam
updated: '2026-12-10'
tags:
- repo
- github
summary: JingwenWang95/DSP-SLAM 的独立仓库级详情；3DV 2021 面向 DeepSDF 形状先验的面向对象 SLAM 系统（C++17 + pybind11 + PyTorch）。
code: https://github.com/JingwenWang95/DSP-SLAM
repository_owner: JingwenWang95
original:
- ../../sources/repos/repo-jingwenwang95-dsp-slam.md
sources:
- ../../sources/repos/repo-jingwenwang95-dsp-slam.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# DSP-SLAM 仓库详情 | JingwenWang95/DSP-SLAM

## 一句话定义

`JingwenWang95/DSP-SLAM` 是 3DV 2021 论文《DSP-SLAM: Object Oriented SLAM with Deep Shape Priors》的官方实现，在 ORB-SLAM2 稀疏特征 SLAM 框架中通过 `pybind11` 耦合 DeepSDF 深度形状先验与 2D/3D 检测器，同步构建稀疏背景点图与致密前景物体地图。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DSP | Deep Shape Priors | 深度形状先验，本仓用 DeepSDF 潜码表示物体类别先验几何 |
| SDF | Signed Distance Function | 有符号距离场，经 Marching Cubes 可提取致密物体三角网格 |
| BA | Bundle Adjustment | 光束法平差，本仓扩展为联合优化相机、路标点与物体位姿图的物体感知 BA |
| DoF | Degrees of Freedom | 自由度，物体在地图中以 7-DoF（平移+旋转+尺度）与形状潜码共同优化 |

## 为什么重要

传统稀疏视觉 SLAM 仅保留孤立三维特征点，缺乏语义实体与完整几何边界；而纯像素级稠密重建在单目或稀疏观测下容易残缺。`DSP-SLAM` 提供了一种紧耦合面向对象 SLAM 的代表性工程实现：支持单目（Freiburg Cars、Redwood Chairs）、双目与双目+LiDAR（KITTI）三种输入模态，在 10 FPS 量级下将检测框/掩码观测与稀疏三角化特征点共同约束至类别级 DeepSDF 形状优化器，并输出紧凑的位姿-形状编码地图。

## 核心机制与资料入口

系统采用“C++17 跟踪与位姿图后端 + `pybind11::embed` Python 检测/形状优化前端”的混合架构：

- **C++ SLAM 后端（`src/`、`CMakeLists.txt`）**：基于 ORB-SLAM2 扩展出 `ObjectDetection`、`MapObject`、`ObjectPoseGraph`、`ObjectDrawer` 与 `ObjectRenderer` 等模块，链接内置修改版 `DBoW2`、`g2o` 及系统 `Eigen3 (>=3.4.0)`、`OpenCV (>=3.2)`、`Pangolin`，生成共享库 `libDSP-SLAM.so` 及两个入口程序 `dsp_slam`（双目/双目+LiDAR，读取 `times.txt`、`image_0/`、`image_1/`）与 `dsp_slam_mono`（单目）。
- **Python 形状重建与检测（`reconstruct/`、`deep_sdf/`、`configs/`）**：通过 `mmdetection`（`configs/config_maskrcnn.py`）进行 2D 语义实例掩码提取，通过 `mmdetection3d`（`configs/config_pointpillars.py`、`config_second.py`）在 KITTI 点云上获取 3D 边界框，再调用 `deep_sdf/deep_sdf_decoder.py` 中的 `Decoder` 与 `reconstruct/optimizer.py` 进行二阶形状与 7-DoF 位姿优化。
- **离线网格重建与可视化（`extract_map_objects.py`、`visualize_map.py`）**：SLAM 退出时调用 `SLAM.SaveEntireMap()` 落盘 `Cameras.txt`、`MapPoints.txt` 与 `MapObjects.txt`（每物体 3 行：ID、3x4 位姿矩阵与形状编码）；随后运行 `extract_map_objects.py` 利用 `MeshExtractor` 执行 Marching Cubes 导出 `.ply` 网格并用 Open3D 展示。

### 项目流程

```mermaid
flowchart LR
    Input["单目 / 双目 / 双目+LiDAR 序列<br/>+ ORBvoc.bin + YAML/JSON 配置"] --> CPP["C++ SLAM (dsp_slam / dsp_slam_mono)<br/>ORB 特征跟踪与局部建图"]
    CPP --> PyEmbed["pybind11::embed 调用 Python<br/>Mask R-CNN + PointPillars + DeepSDF 优化"]
    PyEmbed --> JointBA["联合位姿图 BA<br/>优化相机位姿 / 路标点 / 物体 7-DoF"]
    JointBA --> Save["SaveEntireMap()<br/>输出 Cameras / MapPoints / MapObjects.txt"]
    Save --> Mesh["extract_map_objects.py<br/>DeepSDF Decoder + Marching Cubes -> .ply"]
```

## 源码运行时序图

以下基于 `dsp_slam.cc`、`CMakeLists.txt` 与 `extract_map_objects.py` 展示构建与运行时的双阶段执行时序：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "./dsp_slam (dsp_slam.cc)"
    participant SLAM as "ORB_SLAM2::System (libDSP-SLAM.so)"
    participant Py as "pybind11::embed (reconstruct/ & deep_sdf/)"
    participant Post as "extract_map_objects.py"
    participant Ext as "MeshExtractor & Decoder"

    CLI->>CLI: "LoadImages() 读取 times.txt 与 image_0/image_1 列表"
    CLI->>SLAM: "ORB_SLAM2::System(vocab, settings, seq, STEREO)"
    loop 遍历序列图像帧
        CLI->>SLAM: "SLAM.TrackStereo(imLeft, imRight, tframe)"
        SLAM->>Py: "嵌入调用检测器与 DeepSDF 形状先验二阶优化"
    end
    CLI->>SLAM: "SLAM.SaveEntireMap(map_dir) 写入 MapObjects.txt 等"
    CLI->>SLAM: "SLAM.Shutdown()"
    Post->>Ext: "get_decoder() + MeshExtractor(decoder, code_len, voxels_dim)"
    loop 读取 MapObjects.txt 每个物体
        Post->>Ext: "mesh_extractor.extract_mesh_from_code(code)"
        Post->>Post: "保存 <id>.npy 位姿与 <id>.ply 物体网格"
    end
```

图依据：`dsp_slam.cc`、`CMakeLists.txt`、`extract_map_objects.py` 与 `deep_sdf/deep_sdf_decoder.py`。

## 工程实践

- **Python 环境与 CMake 路径一致性**：由于 C++ 二进制内嵌 `pybind11::embed`，`cmake` 时必须将 `PYTHON_LIBRARIES`、`PYTHON_INCLUDE_DIRS` 与 `PYTHON_EXECUTABLE` 精确指向激活的 Conda 环境（`dsp-slam`），且运行前需激活同一环境并在仓库根目录执行，否则极易触发段错误。
- **老版本 CUDA 与 MMDetection3D 生态限制**：作者明确提示上游 `mmdetection3d` 后续大改导致权重不兼容，因此提供 `build_cuda102.sh` / `build_cuda113.sh` 锁定 `PyTorch 1.10`、`Python 3.7/3.8`、`Eigen3 >= 3.4.0` 与旧版 OpenMMLab 栈；若仅排查 Python 端环境问题，可先脱离 C++ 单独跑 `reconstruct_frame.py`，或把配置中的 `detect_online` 设为 `false` 改用预存 `.lbl` 标签运行。
- **渲染与 GLSL 常见问题**：README FAQ 指出若遇 OpenGL 着色器报错 `GLSL 3.30 is not supported`，可通过 `export MESA_GL_VERSION_OVERRIDE=3.3` 绕过；此外 DeepSDF 权重默认放在 `weights/` 目录，缺失 `specs.json` 会直接报错中断。

## 局限

- 本页基于提交 `ed14d02` 的静态源码与配置文件核对，未配置 CUDA 10.2/11.3 与 MMDetection3D 环境进行编译或运行 KITTI/Freiburg 序列测试。
- 仓库遵循 GPL-3.0 协议（沿用 ORB-SLAM2），`Thirdparty/` 及 `deep_sdf/` 各自保留 BSD/MIT/Apache-2.0 等上游声明（详见 `Dependencies.md`）；由于依赖较旧版本的 CUDA 10.2/11.3 与 MMDetection3D，在现代 GPU 驱动（如 Ada/Blackwell 架构）上源码编译可能面临工具链迁移成本。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/JingwenWang95/DSP-SLAM)
- [核对的 README](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/README.md)
- [Dependencies.md](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/Dependencies.md)
- [dsp_slam.cc](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/dsp_slam.cc)
- [extract_map_objects.py](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/extract_map_objects.py)
- [档案与版本信息](../../sources/repos/repo-jingwenwang95-dsp-slam.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
