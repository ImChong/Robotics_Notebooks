---
type: entity
status: complete
project_id: repo-niessner-voxelhashing
updated: '2026-12-10'
tags:
- repo
- github
summary: niessner/VoxelHashing 的仓库级技术解析；记录其 SIGGRAPH Asia 2013 基于 DirectX 11 与稀疏体素哈希 TSDF 的实时三维重建架构及非商业许可边界。
code: https://github.com/niessner/VoxelHashing
repository_owner: niessner
original:
- ../../sources/repos/repo-niessner-voxelhashing.md
sources:
- ../../sources/repos/repo-niessner-voxelhashing.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# VoxelHashing 仓库详情 | niessner/VoxelHashing

## 一句话定义

`niessner/VoxelHashing` 是 SIGGRAPH Asia 2013 稀疏体素哈希（Voxel Hashing）大规模实时三维重建系统的官方参考代码库，基于 DirectX 11 与可选 CUDA 6.5 实现局部哈希 TSDF 融合、多分辨率相机跟踪与体素块流式换页。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SDF / TSDF | Signed Distance Function / Truncated SDF | 体素内存储的截断符号距离场隐式表面表达 |
| DX11 | DirectX 11 | 仓库主计算管线使用的 Windows GPU 图形与计算着色器 API |
| DXUT | DirectX Utility Library | `DepthSensing.cpp` 依托的窗口初始化与帧渲染事件循环框架 |
| RGB-D | Red Green Blue - Depth | 来自于 Kinect / PrimeSense 或二进制转储传感器的彩色与深度输入流 |

## 为什么重要

早期 KinectFusion 等稠密三维重建系统受限于规则三维体素网格的立方级显存开销，只能覆盖数米见方的桌面或小房间。`VoxelHashing` 提出只对表面附近活跃的 8×8×8 体素块通过空间哈希表动态分配显存，并利用块网格在 GPU 与主机内存之间双向流式换页，成为后续几乎所有实时大规模 TSDF 重建与 SLAM 稠密建图系统（如 InfiniTAM、Voxblox、Nvblox 等）的奠基性基准。

## 核心机制与资料入口

核对 `README.txt`、`DepthSensing/Source/DepthSensing.cpp` 与各 `DX11*.cpp` 模块，工程机制如下：

1. **主入口与参数初始化（`DepthSensing/Source/DepthSensing.cpp`）**：`main()` 读取全局配置与跟踪参数文件（默认 `zParametersDefault.txt`），初始化 `DXUT` 窗口与 Direct3D 11 设备并进入 `DXUTMainLoop()`；同时初始化局部稀疏哈希场景 `DX11SceneRepHashSDF`、流式块网格 `DX11SceneRepChunkGrid` 与传感器封装 `DX11Sensor`（支持在线 Kinect 或离线 `BinaryDumpReader` 回放）。
2. **每帧跟踪、融合与流式调度（`OnD3D11FrameRender` & `DX11CameraTrackingMultiRes.cpp`）**：回调中调用 `g_Sensor.processDepth` 与 `processColor` 获取新帧；若启用跟踪，则由 `DX11CameraTrackingMultiRes` 通过多分辨率点面 ICP 在 GPU 构建线性方程组求解相机刚体变换；随后调用 `g_SceneRepSDFLocal.Integrate(...)` 将当前深度与颜色融合进哈希体素块，并支持根据视图范围将体素块在 GPU 与 CPU 间流式换入换出（`DX11SceneRepChunkGrid`）以及垃圾回收。
3. **表面提取与可视化（`DX11MarchingCubesHashSDF.cpp`）**：在扫描结束或交互提取阶段，调用 Marching Cubes 从哈希表中的等值面提取三角网格（`StopScanningAndExtractIsoSurfaceMC()`），并可计算哈希直方图统计（`DX11HistogramHashSDF`）。

### 项目流程

```mermaid
flowchart LR
    A["Kinect / BinaryDumpReader 深度与彩色流"] --> B["g_Sensor.processDepth / processColor"]
    B --> C["DX11CameraTrackingMultiRes 多分辨率 ICP 位姿估计"]
    C --> D["g_SceneRepSDFLocal.Integrate 稀疏哈希 TSDF 融合"]
    D <--> E["DX11SceneRepChunkGrid CPU-GPU 流式换页"]
    D --> F["DX11MarchingCubesHashSDF 提取三角网格与渲染"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "DepthSensing.cpp (main)"
    participant DXUT as "DXUTMainLoop / OnD3D11FrameRender"
    participant Sensor as "DX11Sensor"
    participant Track as "DX11CameraTrackingMultiRes"
    participant Hash as "DX11SceneRepHashSDF"
    participant MC as "DX11MarchingCubesHashSDF"

    Main->>Main: 读取 GlobalAppState 参数并调用 InitApp()
    Main->>DXUT: DXUTCreateWindow() / DXUTCreateDevice() 进入消息循环
    loop 每帧渲染回调 OnD3D11FrameRender
        DXUT->>Sensor: processDepth() 与 processColor()
        Sensor-->>DXUT: 返回 S_OK 及深度/彩色 SRV
        DXUT->>Track: 多分辨率 ICP 构建线性系统求解相机位姿 transformation
        DXUT->>Hash: Integrate(DepthFErodedSRV, ColorSRV, bitMask, transformation)
    end
    DXUT->>MC: StopScanningAndExtractIsoSurfaceMC() 提取网格
```

图依据：`DepthSensing/Source/DepthSensing.cpp`、`DepthSensing/Source/DX11CameraTrackingMultiRes.cpp` 与 `DepthSensing/Source/DX11MarchingCubesHashSDF.cpp`。

## 工程实践

- **Windows 历史工具链约束**：`README.txt` 说明代码开发于 Visual Studio 2012，强依赖 DirectX SDK（June 2010）、Kinect SDK（< 2.0，2.0+ 与 PrimeSense SDK 为可选）以及可选 NVIDIA CUDA 6.5；在现代 Windows/Visual Studio 或 Linux 环境下无法直接开箱编译，通常需迁移 SDK 或改用后续跨平台重写版本。
- **工程应用边界**：区分实时渲染外观质量、米制几何重建精度以及用于机器人导航/碰撞检测时的空洞与截断带处理策略。

## 局限

- 本页是对固定提交 `421d548` 的静态源码与文档核对，受限于 DirectX 11 与 VS2012/Kinect SDK 环境要求，未在本地执行编译或跑通任何深度序列重建。
- `LICENSE.txt` 为 **CC-BY-NC-SA 3.0 Unported**（禁止未授权商业用途，且衍生作品需相同方式共享）；`README.txt` 亦指出商业使用须提前联系原作者取得授权。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/niessner/VoxelHashing)
- [核对的 README.txt](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/README.txt)
- [LICENSE.txt](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/LICENSE.txt)
- [DepthSensing.cpp](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/DepthSensing/Source/DepthSensing.cpp)
- [DX11CameraTrackingMultiRes.cpp](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/DepthSensing/Source/DX11CameraTrackingMultiRes.cpp)
- [档案与版本信息](../../sources/repos/repo-niessner-voxelhashing.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
