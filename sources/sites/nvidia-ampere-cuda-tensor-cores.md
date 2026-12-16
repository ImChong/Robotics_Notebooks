# NVIDIA 一手归档：CUDA Cores 与 Tensor Cores

- **机构：** NVIDIA
- **核对范围：** GA102 架构白皮书的 GA10x SM、FP32 双路径、第三代 Tensor Core 与附录 A Table 10；Ampere Tuning Guide 的 MMA 类型与 FP32 吞吐；CUDA Programming Guide 的 Warp Matrix Functions；cuBLAS 的 Tensor Core Usage；Nsight Compute 的流水线与 Roofline 说明；RTX 3070 Laptop 官方规格。核对 CUDA Samples v13.0 两个示例的 CPU/GPU 入口与实际计算循环。
- **通读：** 已完成

| 官方一手资料 | 对应事实 |
| --- | --- |
| [GA102 架构白皮书 V1](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf) | GA10x 的 FP32/INT32 路径及 SM 结构；附录 Table 10 是桌面 3070 Founders Edition |
| [Ampere 调优指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/) | 指令支持随架构变化；GA10x 和 GA100 不可混用 |
| [CUDA Programming Guide：Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions) | warp 协作的矩阵乘加、fragment 加载与写回 |
| [cuBLAS：Tensor Core Usage](https://docs.nvidia.com/cuda/cublas/index.html#tensor-core-usage) | 库依据精度、布局与实现选核；输入 dtype 不是执行路径的证据 |
| [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | 看实际指令/管线、访存和吞吐，而不只看峰值 |
| [GeForce RTX 30 Laptop 规格](https://www.nvidia.com/en-us/geforce/laptops/30-series/#specs) | RTX 3070 Laptop GPU 的 CUDA 核数为 5,120，与桌面版 5,888 不同 |
| [v13.0 vectorAdd](https://github.com/NVIDIA/cuda-samples/blob/v13.0/Samples/0_Introduction/vectorAdd/vectorAdd.cu) | 每个有效索引执行逐元素 FP32 加法 |
| [v13.0 cudaTensorCoreGemm](https://github.com/NVIDIA/cuda-samples/blob/v13.0/Samples/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu) | FP16 输入、FP32 累加的 WMMA 分块 GEMM，两条内核路径都调用 mma_sync |

文档和静态源码核对；没有运行 GPU 样例或测量实际吞吐。
