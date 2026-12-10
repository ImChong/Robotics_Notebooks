# niessner/VoxelHashing：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/niessner/VoxelHashing
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `421d548cca570ec14d51148cd6e4e5aca45652ef` 下的 `README.txt`、`LICENSE.txt`、`DepthSensing/Source/DepthSensing.cpp`、`DepthSensing/Source/DX11CameraTrackingMultiRes.cpp`、`DepthSensing/Source/DX11HistogramHashSDF.cpp` 与 `DepthSensing/Source/DX11MarchingCubesHashSDF.cpp`。
- **通读：** 已完成
- **核对的提交：** `421d548cca570ec14d51148cd6e4e5aca45652ef`
- **README：** https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/README.txt
- **维护方短描述：** \[Siggraph Asia 2013\] Large-Scale, Real-Time 3D Reconstruction
- **核对结论：** 该仓库是 SIGGRAPH Asia 2013 经典大规模实时三维重建论文 *Real-time 3D Reconstruction at Scale using Voxel Hashing* 的官方参考实现，基于 Windows Visual Studio 2012、DirectX 11（DXUT 框架）、Kinect SDK 与可选 NVIDIA CUDA 6.5 构建。主程序入口 `DepthSensing/Source/DepthSensing.cpp` 接收全局与跟踪参数文件（默认 `zParametersDefault.txt`），初始化 `DX11Sensor`、`DX11SceneRepHashSDF`（局部体素哈希 TSDF 表示）与 `DX11SceneRepChunkGrid`（CPU-GPU 块流式换入换出）并进入 `DXUTMainLoop()`，在每帧 `OnD3D11FrameRender` 回调中完成深度与彩色帧读取、融合积分（`g_SceneRepSDFLocal.Integrate`）以及 Marching Cubes 网格提取。仓库 `LICENSE.txt` 采用 Creative Commons `CC-BY-NC-SA 3.0 Unported`（非商业用途），同时 README 说明商业使用需单独联系作者授权。

## 已核对的关键文件

- [README.txt](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/README.txt)
- [LICENSE.txt](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/LICENSE.txt)
- [DepthSensing/Source/DepthSensing.cpp](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/DepthSensing/Source/DepthSensing.cpp)
- [DepthSensing/Source/DX11CameraTrackingMultiRes.cpp](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/DepthSensing/Source/DX11CameraTrackingMultiRes.cpp)
- [DepthSensing/Source/DX11MarchingCubesHashSDF.cpp](https://github.com/niessner/VoxelHashing/blob/421d548cca570ec14d51148cd6e4e5aca45652ef/DepthSensing/Source/DX11MarchingCubesHashSDF.cpp)
