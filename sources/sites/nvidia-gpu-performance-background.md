# NVIDIA GPU Performance Background User's Guide · GPU 性能基础官方指南

- **原文：** [NVIDIA Deep Learning Performance Documentation](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)
- **类型：** site（NVIDIA 官方文档）
- **查阅日期：** 2026-12-08。
- **核对范围：** 官方 HTML 指南的 GPU 架构、线程块与执行模型、算力/访存/延迟限制、典型 DNN 算子及表 1；独立的卷积和矩阵乘手册仅作延伸。
- **通读：** 已完成
- **映射：** [机器人低延迟推理与 GPU 排障速查](../../wiki/queries/robot-inference-deployment-profiling.md)

V100 FP16 表 1：1024 输入、4096 输出的全连接层，batch=1 约 1 FLOP/B，batch=512 约 315 FLOP/B。硬件计算率与带宽之比随精度和内存层级改变；并行度不足时仍可能由延迟主导。
