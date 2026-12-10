# NVIDIA DALI: Accelerated Data Loading · 加速数据加载与预处理 一手资料档案

- **类型：** 官方技术文档与源码
- **入库日期：** 2026-12-10
- **通读：** 已完成
- **核对范围：** 官方 WebDataset 图像端到端示例及内存视频算子文档，固定 v2.4.0 的归档读取、视频混合后端和硬解回调。代码提交 3c14d036e5b911b192b8835f8008358c9b78b22a；DALI 仓库 Apache-2.0，不代表第三方视频组件使用相同许可。
- **验证边界：** 技术文档与关键源码审阅；没有运行 GPU 解码、硬件或训练吞吐测试。

## 官方原文与代码

- [NVIDIA DALI 官方文档](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/)
- [官方 WebDataset JPEG 示例](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/general/data_loading/webdataset_reader/pipeline_mode.html)
- [内存视频解码算子](https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/operations/nvidia.dali.fn.decoders.video.html)
- [v2.4.0 TAR 读取实现](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/reader/loader/webdataset_loader.cc#L313-L386)
- [v2.4.0 视频混合后端](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/video/decoder/video_decoder_mixed.cc)
- [CUDA 视频解码提交与映射](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/video/frames_decoder_gpu.cc#L440-L545)

## 对应 Wiki

- [NVIDIA DALI: Accelerated Data Loading · 加速数据加载与预处理](../../wiki/entities/nvidia-dali.md)
