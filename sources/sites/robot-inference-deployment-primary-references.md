# 机器人推理部署与 GPU 排障：一手资料索引

- **类型：** 公开原始资料索引（不转存私人附件）。
- **核对日期：** 2026-12-08。
- **映射：** [机器人低延迟推理与 GPU 排障速查](../../wiki/queries/robot-inference-deployment-profiling.md)。

| 主题 | 第一手入口 | 核对口径 |
|---|---|---|
| PyTorch 编译 | [ASPLOS 2024 论文](https://doi.org/10.1145/3620665.3640366)、[作者 PDF](https://docs.pytorch.org/assets/pytorch2-2.pdf)、[graph break](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html)、[AOT 编译](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_compile.html) | 论文摘要 A100 推理 2.27×、训练 1.41× 为几何平均；当前 API 约束以官方文档为准。 |
| ONNX 与 TensorRT | [ONNX IR](https://onnx.ai/onnx/repo-docs/IR.html)、[算子](https://onnx.ai/onnx/operators/index.html)、[ORT TensorRT EP](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)、[支持矩阵](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) | 交换格式、子图执行和序列化计划不是同一层。 |
| DRIVE 与异构运行 | [DRIVE 文档](https://developer.nvidia.com/drive/documentation)、[CUDA 的 NvSci 互操作](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)、[TensorRT DLA](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dla.html) | 按 SoC、发行包、驱动、安全配置分别核对。 |
| Tesla | [Hot Chips 31 原始讲稿](https://old.hotchips.org/hc31/HC31_2.3_Tesla_Hotchips_ppt_Final_0817.pdf)、[IEEE Micro 出版记录](https://doi.org/10.1109/MM.2020.2975764) | 引用讲稿中 2019 年硬件证据；不推断更新代内部格式。 |
| GPU 性能与采集 | [GPU 性能基础](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)、[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)、[Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)、[Compute Triage](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html) | Roofline、时间线、kernel 计数器及真实端到端延迟采用不同证据。 |
