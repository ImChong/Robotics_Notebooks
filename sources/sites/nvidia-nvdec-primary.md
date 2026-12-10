# NVIDIA NVDEC: Hardware Video Decoding · 专用视频硬件解码 一手资料档案

- **类型：** 官方技术文档与源码
- **入库日期：** 2026-12-10
- **通读：** 已完成
- **核对范围：** NVIDIA Video Codec SDK 13.1 编程指南及应用说明，硬件支持表与旧版官方 AppDec 调用路径。旧样例固定 aa3544dcea2fe63122e4feb83bf805ea40e58dbe，不是 13.1 发行源码。
- **验证边界：** 技术文档与关键源码审阅；没有运行 GPU 解码、硬件或训练吞吐测试。

## 官方原文与代码

- [NVIDIA NVDEC SDK 13.1 编程指南](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvdec-video-decoder-api-prog-guide/index.html)
- [应用说明](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvdec-application-note/index.html)
- [官方显卡支持矩阵](https://developer.nvidia.com/video-encode-decode-support-matrix)
- [固定提交旧版 AppDec](https://github.com/NVIDIA/video-sdk-samples/blob/aa3544dcea2fe63122e4feb83bf805ea40e58dbe/Samples/AppDecode/AppDec/AppDec.cpp#L36-L70)
- [固定提交解码和帧映射](https://github.com/NVIDIA/video-sdk-samples/blob/aa3544dcea2fe63122e4feb83bf805ea40e58dbe/Samples/NvCodec/NvDecoder/NvDecoder.cpp#L421-L535)

## 对应 Wiki

- [NVIDIA NVDEC: Hardware Video Decoding · 专用视频硬件解码](../../wiki/entities/nvidia-nvdec.md)
