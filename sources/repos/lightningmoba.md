# Tencent LightningMoBA 官方实现｜Official implementation

- **仓库：** <https://github.com/Tencent/LightningMoBA>
- **版本：** [5eea2a83594e481711e91aba1f35fc87c4988a02](https://github.com/Tencent/LightningMoBA/tree/5eea2a83594e481711e91aba1f35fc87c4988a02)，2026-12-03 核对。
- **许可证：** 项目根许可证为 BSD-3-Clause；附带第三方源码另见其许可。
- **论文：** [原文归档](../papers/lightningmoba-arxiv-2611-26268.md)；README 是官方实现入口。
- **核对范围：** README、许可证、示例、默认和固定预算 API、CSC/Q-CSR 及 CUDA 路由/合并调用、SM90 工作表构建，以及基准说明；未构建 CUDA 扩展、未执行 GPU 测试。
- **发布范围：** Python、CUDA/Triton 源码、示例、测试及微基准可读；不附 RULER 端到端实验的内部 GQA-30B-A3B 权重或模型张量抓取。公开默认动态路径仅前向，不等于论文训练对照的适配反向实现。

| 入口 | 作用与限制 |
|---|---|
| `examples/selector_attention.py --seq-len 512 --alpha 0.9 --check` | 跑分阶段 block128 prefill 和独立 FP32 稠密参考，需已编译扩展与 Hopper SM90。示例阈值并未校准到 Top-16。 |
| `lightning_moba/lightning_moba_interface.py:lightning_moba_varlen_func` | 默认因果动态路由；SM90、BF16、D128、CUDA ≥12.3、推理且不需要梯度。紧凑 CSC 有主机同步，完整路径不支持 CUDA Graph capture。 |
| `lightning_moba/triton_kv_centric.py:lightning_moba_cuda_kv_centric_func` | 示例显式调 `backend="sm90"`，转调 `moba_sm90_phase4b_csc_pipe` 和 `moba_combine_q_csr`。 |
| `lightning_moba_topk_varlen_func` / `lightning_moba_block8_func` | 分别是有反向的固定 Top-K 对照和独立细粒度推理 API，不是主实验的 block128 路径。 |
| `benchmarks/bench_routing_sweep.py` | 对照路由与 CSC，不计注意力、池化和校准。按实际选中对齐预算，无法匹配时不报加速；可用合成张量或可信模型抓取。 |

## 对 Wiki 的映射

- [LightningMoBA 论文节点](../../wiki/entities/paper-lightningmoba.md)
