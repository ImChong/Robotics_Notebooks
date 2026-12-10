# state-spaces/mamba：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/state-spaces/mamba
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `e9594ce1c732d97440f0332fdc43170a2294dbfa` 下的 `README.md`、`LICENSE`、`pyproject.toml`、`setup.py`、`mamba_ssm/__init__.py`、`mamba_ssm/models/mixer_seq_simple.py`、`csrc/selective_scan/selective_scan.cpp`、`benchmarks/benchmark_generation_mamba_simple.py` 与 `evals/lm_harness_eval.py`。
- **通读：** 已完成
- **核对的提交：** `e9594ce1c732d97440f0332fdc43170a2294dbfa`
- **README：** https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/README.md
- **维护方短描述：** Mamba SSM architecture
- **文档段落：** 入门指引、部署或推理说明、引用信息
- **核对结论：** `state-spaces/mamba`（`mamba_ssm` v2.3.2.post1，Apache-2.0 协议）是选择性状态空间模型（Mamba-1、Mamba-2 SSD 与 Mamba-3）的官方 PyTorch、Triton/TileLang/Quack 及 CUDA/HIP 实现仓库。核心包导出 `selective_scan_fn`、`Mamba`、`Mamba2`、`Mamba3` 与 `MambaLMHeadModel`（在 `mixer_seq_simple.py` 中通过 `create_block` 混合构建 SSM 层、可选 `MHA` 注意力层与 `GatedMLP` 并支持自回归缓存生成），同时提供 `TensorParallel` 分布式线性层与 `benchmarks/`、`evals/` 评测入口。`setup.py` 默认安装纯 Python/Triton 等内核依赖而不编译 `selective_scan_cuda`（Mamba-1 CUDA 扩展），仅当显式设置 `MAMBA_KEEP_CUDA_BUILD=TRUE` 时才下载或本地编译 CUDA/ROCm 扩展。

## 已核对的关键文件

- [README.md](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/README.md)
- [setup.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/setup.py)
- [mamba_ssm/models/mixer_seq_simple.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/models/mixer_seq_simple.py)
- [benchmarks/benchmark_generation_mamba_simple.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/benchmarks/benchmark_generation_mamba_simple.py)
- [csrc/selective_scan/selective_scan.cpp](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan.cpp)
