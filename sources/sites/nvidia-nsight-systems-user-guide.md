# NVIDIA Nsight Systems User Guide · NVIDIA Nsight Systems 官方用户指南

> 来源归档

- **标题：** NVIDIA Nsight Systems User Guide
- **类型：** site（NVIDIA 官方工具文档）
- **链接：** <https://docs.nvidia.com/nsight-systems/UserGuide/index.html>
- **版本：** 站点标为 v2026.6；同版 [Release Notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) 单列 2026.6.1 更新。不能据此推定已装 CLI 版本。
- **入库日期：** 2026-12-08
- **核对范围：** NVIDIA v2026.6 User Guide 完整单页的 35 个一级主题，逐章核对 CLI/GUI、容器与调度、平台差异、CUDA 与图形、CPU/GPU/SoC、视频、网络与存储、Python、DRIVE、插件、报告及排错；命令选项表核对适用条件和本笔记所用标志。外链的安装、采集后分析和第三方资源不是本次通读对象；未执行各平台示例。
- **通读：** 已完成
- **源码：** 指南公开 CLI 与使用示例，未提供采集器/GUI 的完整官方源码入口；不把可下载工具或 NVTX 埋点 API 当成 profiler 源码。
- **沉淀到 wiki：** [NVIDIA Nsight Systems](../../wiki/entities/nvidia-nsight-systems.md)

## 复查入口

| 官方段落 | 本次提取的知识 |
|---|---|
| [Focused Profiling](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling) / [NVTX Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#nvtx-trace) | 区分标记业务区间和触发采集；暖机后只取有代表性的窗口。 |
| [CLI 示例](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#example-single-command-lines) / [统计示例](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#example-stats-command-sequences) | `nsys profile` 录制；`.nsys-rep` 可用 GUI 打开，`nsys stats` 可导出 SQLite 供报告脚本使用。 |
| [CUDA Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-trace) / [CUDA Graph Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-graph-trace) | CPU 上的提交 API 与 GPU 执行分开观察；图级采集优先，节点级仅用于定位。 |
| [GPU Metrics](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics) / [Timeline View](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#timeline-view) | 设备级采样不做进程归因；用关联事件追踪提交、拷贝与 kernel。 |
| [CLI Troubleshooting](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-troubleshooting) | GUI 读取报告时先核对与采集 CLI 的版本兼容；缺失活动先排除未启用采集或未完整落盘。 |
| [图形 API 与卡顿](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#stutter-analysis) / [视频采集](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#nvidia-video-profiling) | 图形呈现、GPU 视频引擎与 CPU 端编解码 API 是不同事件来源，不能互相替代。 |
| [容器、调度与云](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#container-scheduler-and-cloud-support) / [DRIVE Hypervisor](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#profiling-with-drive-hypervisor) | 采集能力依赖宿主 perf、容器配置及目标平台；XHV 对时与符号和普通 Linux CPU 采样不同。 |
| [通信追踪](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#network-communication-profiling) / [网络硬件](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#network-hardware-profiling) / [存储](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#network-storage-profiling) | 软件 API、异步 GPU 调度、NIC 和存储计数器各有观测范围，不把设备级信号当作单请求的时延。 |
| [插件与 NVTXT](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#adding-your-own-collection-to-a-report) / [多报告对齐](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#time-synchronization) | 外部事件可经插件或 NVTXT 并入报告；先明确时钟基准、误差和可信范围。 |
