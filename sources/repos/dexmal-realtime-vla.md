# Dexmal/realtime-vla

> 来源归档（repo）

- **代码：** <https://github.com/Dexmal/realtime-vla>
- **核对快照：** [`eb46c8d`](https://github.com/Dexmal/realtime-vla/tree/eb46c8d8ccf5216fd4bb71a48429f2da9dcf36a0)
- **开放状态：** 已开源 $\pi_0$ / $\pi_{0.5}$ / DM0 Triton 融合推理内核、JAX 权重转换脚本、正确性校验与基准测速脚本。
- **核对范围：** `README.md`、`benchmark.py`、`pi0_infer.py`、`pi05_infer.py`、`dm0_infer.py`、`test.py`。
- **通读：** 已完成

## 核心入口与模块

- 测速与调用入口：`benchmark.py`（`benchmark_pi0` / `benchmark_pi05` / `benchmark_dm0`），实际工程通过导入 `Pi0Inference` / `Pi05Inference` / `DM0Inference` 使用。
- `Pi0Inference`（`pi0_infer.py`）：初始化预分配权重/中间缓冲字典并在 `record_run()` / `record_infer_graph()` 中录制 CUDA Graph；`forward(observation_images_normalized, observation_state_normalized, diffusion_noise)` 直接回放静态图并调用带 `pdl_kernel` / `pdl_scope` 调度的 Triton 融合 GEMM/RMSNorm/GELU/流匹配去噪核，跳过 JAX/PyTorch Python kernel 启动开销。
- 一致性检查：`test.py` 对比 Triton 与原始 JAX 输出 MAE。

## 对 wiki 的映射

- [`wiki/entities/paper-agentic-2510-26742.md`](../../wiki/entities/paper-agentic-2510-26742.md)
