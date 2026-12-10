---
type: entity
status: complete
project_id: repo-nvidia-isaac-nvblox
updated: '2026-12-10'
tags:
- repo
- github
summary: nvidia-isaac/nvblox 的独立仓库级详情；面向机器人 RGB-D/LiDAR 的 CUDA GPU 加速 TSDF/ESDF 实时三维重建库与 nvblox_torch PyTorch 封装。
code: https://github.com/nvidia-isaac/nvblox
repository_owner: nvidia-isaac
original:
- ../../sources/repos/repo-nvidia-isaac-nvblox.md
sources:
- ../../sources/repos/repo-nvidia-isaac-nvblox.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# nvblox 仓库详情 | nvidia-isaac/nvblox

## 一句话定义

`nvidia-isaac/nvblox` 是面向机器人实时三维重建与导航避障的 CUDA GPU 加速体素符号距离场库，支持将 RGB-D、LiDAR 与深度特征融合为 TSDF/占据层，并高速生成网格与 2D/3D ESDF，提供 C++、PyTorch（`nvblox_torch`）与 Isaac ROS 2 接口。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TSDF | Truncated Signed Distance Field | 截断符号距离场，用于融合深度观测并提取表面彩色/特征网格 |
| ESDF | Euclidean Signed Distance Field | 欧氏符号距离场，支持 2D 切片（`k2D`）与 3D（`k3D`）距离及梯度查询 |
| CUDA | Compute Unified Device Architecture | NVIDIA GPU 并行计算平台，本库核心体素哈希、投影积分与距离变换均在 CUDA 上执行 |
| RGB-D | Red Green Blue - Depth | 彩色与深度图像传感器流，驱动在线三维重建与动态障碍物分离 |

## 为什么重要

在机器人机载 Jetson 或工作站 GPU 上，基于 CPU 的体素建图往往难以在高分辨率（如厘米级体素）与高帧率多相机流下同时输出网格和规划用 ESDF。`nvidia-isaac/nvblox` 将哈希体素块（`LayerCake`）、投影积分器、动态前景/背景双图分离（`MultiMapper`）以及深度视觉特征融合全部下沉到 CUDA Kernel 中，并通过 `nvblox_torch` 直接对接 PyTorch GPU 张量零拷贝工作流，成为 NVIDIA Isaac 生态中的核心三维重建组件。

## 核心机制与资料入口

- **C++ 核心建图管线（`nvblox/include/nvblox/mapper/mapper.h`）**：`Mapper`（继承 `MapperBase`，内部以 `LayerCake` 统一管理 `TsdfLayer`、`OccupancyLayer`、`ColorLayer`、`FeatureLayer`、`EsdfLayer`、`ColorMeshLayer` 与 `FeatureMeshLayer`）封装投影深度/彩色/LiDAR/自由空间积分器、时间衰减器（`TsdfDecayIntegrator` / `OccupancyDecayIntegrator`）、动态检测及基于 `BlocksToUpdateTracker` 的增量网格与 ESDF 更新。
- **数据集 Fuser 可执行入口（`executables/src/fuser/`）**：仓库提供 `fuse_3dmatch`、`fuse_replica`、`fuse_redwood`、`fuse_lidarply`、`fuse_cusfm` 等二进制程序。以 `fuse_3dmatch.cpp` 为例，通过 gflags 创建 `datasets::threedmatch::createFuser`，实例化包含静态/前景双映射器的 `MultiMapper`（支持动态映射与静态占据模式），在 `Fuser::run()` 中逐帧积分并输出彩色网格、TSDF/ESDF 点云 `.ply` 或序列化地图文件。
- **PyTorch GPU 接口（`nvblox_torch/nvblox_torch/mapper.py`）**：`nvblox_torch.Mapper` 通过 C++ 扩展（`nvblox_torch/cpp`）封装底层 `Mapper`，直接接收 GPU `float32` 深度张量、`uint8` 彩色张量与 `float16` 特征张量（位姿 `t_w_c` 放在 CPU `(4, 4)` 张量），支持多分辨率多地图并行（`mapper_id`）、掩码过滤以及 `update_esdf()` / `update_color_mesh()` / `decay()` 调用。

### 项目流程

```mermaid
flowchart LR
  IN["传感器输入<br/>(RGB-D / LiDAR / Feature 张量 + 位姿)"] --> INT["CUDA 投影积分器<br/>(TSDF / Occupancy / Color / Feature)"]
  INT --> LAYER["LayerCake GPU 体素块层<br/>+ BlocksToUpdateTracker"]
  LAYER --> ESDF["ESDF 积分器<br/>(k2D / k3D 欧氏距离场)"]
  LAYER --> MESH["MeshIntegrator<br/>提取 ColorMesh / FeatureMesh"]
  ESDF --> OUT["ESDF 查询与梯度 / .ply 导出 / PyTorch 张量"]
  MESH --> OUT
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Caller as "PyTorch 脚本 / fuse_3dmatch"
  participant PyMap as "nvblox_torch.Mapper / Fuser"
  participant CppMap as "C++ Mapper / MultiMapper"
  participant Layer as "LayerCake (TSDF/ESDF/Mesh)"
  Caller->>PyMap: "构造 Mapper(voxel_sizes_m, integrator_types)"
  PyMap->>CppMap: "初始化底层 C++ Mapper 与 CUDA Stream"
  loop "每帧传感器数据"
    Caller->>PyMap: "add_depth_frame(depth_gpu, t_w_c_cpu, sensor)"
    PyMap->>CppMap: "integrate_depth() 投影融合至 GPU 体素块"
    CppMap->>Layer: "更新 TsdfLayer 并标记 BlocksToUpdateTracker"
    opt "需要更新距离场或网格"
      Caller->>PyMap: "update_esdf() / update_color_mesh()"
      PyMap->>CppMap: "仅重算变更块并写入 EsdfLayer / ColorMeshLayer"
    end
  end
  Caller->>PyMap: "查询 ESDF 距离/梯度或导出 .ply 网格"
```

*图依据：基于 `nvblox/include/nvblox/mapper/mapper.h`、`nvblox_torch/nvblox_torch/mapper.py`、`executables/src/fuser/fuse_3dmatch.cpp` 与 `executables/src/fuser/fuser.cpp` 源码整理。*

## 工程实践

- **CMake / Bazel 与 CUDA 编译**：顶层 `CMakeLists.txt`（项目版本 `0.0.10`）要求 `CMake >= 3.22.1` 及 CUDA 编译器，支持 `BUILD_PYTORCH_WRAPPER`、`BUILD_RENDERER`、`BUILD_TESTING` 与 `BUILD_BENCHMARKS` 选项，并可通过 `-DCMAKE_CUDA_ARCHITECTURES` 指定目标算力架构（仓库同时维护 `BUILD.bazel` / `MODULE.bazel` 与 `docker/Dockerfile.*` 开发镜像）。
- **`nvblox_torch` 依赖约束**：`nvblox_torch/pyproject.toml` 限定 `torch<=2.9.1` 与 `numpy>=1.24,<1.27`，`setup.py` 会读取 `CUDA_VERSION` 与 `lsb_release` 自动拼接 wheel 平台后缀（如 `+cu12ubuntu22`）。
- **ROS 2 生态分离**：本仓库聚焦核心 CUDA 库、离线 fuser 与 PyTorch 接口；完整的 ROS 2 封装节点与 Isaac ROS 示例位于配套的 `nvidia-isaac-ros` 文档体系。

## 局限

- 本页是对 `public` 分支提交 `5bd2d73d` 的静态源码核对，未在本地执行 CUDA 编译、Docker 构建、fuser 数据集融合或 `nvblox_torch` GPU 运行测试。
- 仓库强依赖 NVIDIA GPU 与 CUDA 运行时，且 `nvblox_torch` 对 PyTorch 与 NumPy 版本上界有明确约束，不支持纯 CPU 或非 NVIDIA GPU 硬件加速。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/nvidia-isaac/nvblox)
- [核对的 README](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/README.md)
- [顶层构建配置 CMakeLists.txt](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/CMakeLists.txt)
- [核心头文件 mapper.h](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/nvblox/include/nvblox/mapper/mapper.h)
- [PyTorch 封装 nvblox_torch/mapper.py](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/nvblox_torch/nvblox_torch/mapper.py)
- [档案与版本信息](../../sources/repos/repo-nvidia-isaac-nvblox.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
