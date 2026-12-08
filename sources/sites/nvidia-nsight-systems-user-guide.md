# NVIDIA Nsight Systems User Guide · NVIDIA Nsight Systems 官方用户指南

> 来源归档

- **标题：** NVIDIA Nsight Systems User Guide
- **类型：** site（NVIDIA 官方工具文档）
- **链接：** <https://docs.nvidia.com/nsight-systems/UserGuide/index.html>
- **版本：** 站点标为 v2026.6；同版 [Release Notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) 单列 2026.6.1 更新。不能据此推定已装 CLI 版本。
- **入库日期：** 2026-12-08
- **核对范围：** 取得整份官方 HTML；已核对聚焦采集与 NVTX、CLI 命令及报告示例、CUDA API/工作流与 CUDA Graph、GPU Metrics、Python/PyTorch、GUI 时间线、CLI 排错与采集开销。专门的图形、分布式网络与存储、DRIVE、插件及其他平台配置尚未逐节核对。
- **通读：** 未完成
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
