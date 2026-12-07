# CUDA Minor Version Compatibility · CUDA 小版本兼容性

> 来源归档

- **标题：** Minor Version Compatibility
- **类型：** site（NVIDIA CUDA Compatibility 官方指南）
- **链接：** <https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html>
- **入库日期：** 2026-12-07
- **通读：** 已完成
- **核对范围：** 完整阅读 Minor Version Compatibility 独立页面的版本表、官方输出示例、应用限制和部署说明；不表示通读整套 CUDA 文档。
- **沉淀到 wiki：** [NVIDIA CUDA](../../wiki/entities/nvidia-cuda.md)

## 原文要点

- 从 CUDA 11 开始，在同一 CUDA 大版本系列内，应用可以在满足最低要求的驱动上运行，但功能可能受限。表 1 列出 CUDA 13.x 的最低驱动分支 R580，12.x 为 R525；12.x 小版本兼容区间的上界并不排除其通过驱动向后兼容在更新分支上运行。具体平台及精确版本仍应查对应的发行说明。
- NVIDIA 用 R580.65.06 与 Tesla T4 演示：驱动报告 CUDA 13.0，同时使用 CUDA 13.4 Runtime 构建的 `deviceQuery` 可以通过。该例只说明小版本兼容条件下的具体测试，不足以保证其他应用使用的新特性。
- 新特性可能同时依赖 Toolkit 与驱动。旧驱动遇到较新的 PTX 时也可能不支持即时编译；构建时应明确目标 GPU 架构。文档同时区分驱动向后兼容与面向特定环境的前向兼容包。
