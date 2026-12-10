---
type: entity
status: complete
project_id: repo-state-spaces-mamba
updated: '2026-12-10'
tags:
- repo
- github
summary: state-spaces/mamba 的仓库级技术解析；记录其 Mamba-1/2/3 选择性状态空间架构、MixerModel/MambaLMHeadModel 实现、Triton/TileLang/CUDA 核构建策略及推理评测入口。
code: https://github.com/state-spaces/mamba
repository_owner: state-spaces
original:
- ../../sources/repos/repo-state-spaces-mamba.md
sources:
- ../../sources/repos/repo-state-spaces-mamba.md
related:
- ../methods/generative-world-models.md
- ../methods/robot-policy-learning.md
---

# mamba 仓库详情 | state-spaces/mamba

## 一句话定义

`state-spaces/mamba` 是采用 Apache-2.0 协议开源的选择性状态空间模型（Mamba、Mamba-2 与 Mamba-3）官方实现库（`mamba_ssm`），提供线性时间复杂度序列建模模块、混合语言模型骨干与硬件感知 CUDA/Triton 算子。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SSM | State Space Model | 通过隐状态递推实现线性序列长度复杂度的状态空间模型（`Mamba`、`Mamba2`、`Mamba3`） |
| SSD | Structured State Space Duality | Mamba-2（arXiv:2405.21060）提出的将 SSM 与结构化注意力对偶统一的算法 |
| MHA | Multi-Head Attention | `mixer_seq_simple.py` 支持在 `attn_layer_idx` 指定层插入混合的多头注意力模块 |
| ABI | Application Binary Interface | `setup.py` 中 `MAMBA_FORCE_CXX11_ABI` 控制的 PyTorch C++ 扩展二进制兼容开关 |

## 为什么重要

自回归 Transformer 的注意力计算随序列长度呈二次复杂度且 KV Cache 显存开销大，在长时序机器人轨迹建模、世界模型与高帧率多模态序列推理中存在吞吐瓶颈。`state-spaces/mamba` 给出了工业级硬件感知实现，同一包内演进了 Mamba-1（选择性扫描 `selective_scan`）、Mamba-2（SSD 分块矩阵乘）与 Mamba-3（arXiv:2603.15569），并支持与标准 MHA 混合编排及张量并行扩展。

## 核心机制与资料入口

核对 `README.md`、`pyproject.toml`、`setup.py`、`mamba_ssm/` 及 `benchmarks/`、`evals/` 后，仓库架构如下：

1. **三代 SSM 核心算子与模块（`mamba_ssm/__init__.py` & `csrc/selective_scan/`）**：导出 `selective_scan_fn`、`mamba_inner_fn`、`Mamba`、`Mamba2`、`Mamba3` 与 `MambaLMHeadModel`。Mamba-1 依托 `csrc/selective_scan/` 中的 CUDA/HIP C++ 扩展支持 FP16/BF16/FP32 实数与复数前反向扫描；新版默认依赖引入了 `triton>=3.5.0`、`tilelang==0.1.8`、`quack-kernels>=0.3.4` 与 `apache-tvm-ffi<=0.1.12` 支持现代 GPU 算子实现。
2. **混合骨干与推理生成（`mamba_ssm/models/mixer_seq_simple.py`）**：`create_block()` 按 `ssm_cfg["layer"]` 在 `Mamba1`/`Mamba2`/`Mamba3` 间选择混合器，或按 `attn_layer_idx` 插入 `MHA`，配合 `RMSNorm`/`LayerNorm` 与 `GatedMLP` 组成 `MixerModel`；外层 `MambaLMHeadModel` 继承 `GenerationMixin` 支持 CUDA Graph（`cg=True`）加速自回归生成，另有 `mamba_ssm/distributed/tensor_parallel.py` 提供序列并行 `ParallelLinearFunc`。
3. **基准测试与语言评测（`benchmarks/` & `evals/`）**：`benchmarks/benchmark_generation_mamba_simple.py` 使用 `MambaLMHeadModel.from_pretrained(...)` 在 CUDA 上对指定 prompt 或随机 token 序列做带/不带 CUDA Graph 的生成吞吐测试；`evals/lm_harness_eval.py` 注册 `@register_model("mamba")` 接入 `lm_eval` 评测框架。

### 项目流程

```mermaid
flowchart LR
    A["输入序列 / Token IDs"] --> B["MixerModel (create_block 按层装配)"]
    B --> C{"layer_idx 是否在 attn_layer_idx"}
    C -- "否" --> D["Mamba / Mamba2 / Mamba3 (SSM + optional causal-conv1d)"]
    C -- "是" --> E["MHA 多头注意力层"]
    D --> F["RMSNorm / LayerNorm + GatedMLP"]
    E --> F
    F --> G["MambaLMHeadModel (lm_head + GenerationMixin)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Bench as "benchmark_generation_mamba_simple.py"
    participant LM as "MambaLMHeadModel (mixer_seq_simple.py)"
    participant Blk as "Block / MixerModel"
    participant SSM as "Mamba / Mamba2 / Mamba3"
    participant Kernel as "Triton / TileLang / selective_scan_cuda"

    Bench->>LM: from_pretrained(model_name, device="cuda", dtype=float16)
    LM->>Blk: 逐层 create_block(ssm_cfg, attn_layer_idx) 构建骨干
    Bench->>LM: model.generate(input_ids, max_length, cg=True)
    loop 自回归生成 / 前向步进
        LM->>Blk: forward(hidden_states, inference_params)
        Blk->>SSM: 调用 Mamba/Mamba2/Mamba3 步进或序列扫描
        SSM->>Kernel: 分派 GPU 扫描核或步进算子更新状态
        Kernel-->>LM: 返回隐藏状态并经 lm_head 输出 logits
    end
```

图依据：`mamba_ssm/__init__.py`、`mamba_ssm/models/mixer_seq_simple.py`、`benchmarks/benchmark_generation_mamba_simple.py` 与 `csrc/selective_scan/selective_scan.cpp`。

## 工程实践

- **安装模式与 CUDA 扩展开关**：`pyproject.toml` 要求 Python `>= 3.10` 且刻意将 `torch` 从 `build-system` 隔离以免拉取 CPU 版 PyTorch，安装时须预先装好 CUDA 版 PyTorch 并加 `--no-build-isolation`。当前版本默认安装不含 `selective_scan_cuda`（Mamba-1 所需），若需启用需设置 `MAMBA_KEEP_CUDA_BUILD=TRUE pip install mamba-ssm --no-build-isolation`（或加装 `"mamba-ssm[causal-conv1d]"`）。
- **机器人迁移注意**：将通用序列骨干用于具身智能世界模型或策略网络时，需明确输入模态编码器、多步闭环预测误差累积以及端侧控制频率下的推理延迟约束，不能直接用语言建模吞吐代表闭环控制效果。

## 局限

- 本页是对固定提交 `e9594ce` 的静态源码与构建配置核对，未在带 NVIDIA/AMD GPU 的环境下编译 `selective_scan_cuda`、安装 `tilelang`/`quack-kernels`，也未运行 `benchmark_generation_mamba_simple.py` 或 `lm_harness_eval.py`。
- 仓库采用 `Apache-2.0` 协议，但实际使用的预训练模型权重及 `causal-conv1d`/`triton` 等依赖各自遵循对应许可证。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/state-spaces/mamba)
- [核对的 README](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/README.md)
- [setup.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/setup.py)
- [mamba_ssm/models/mixer_seq_simple.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/models/mixer_seq_simple.py)
- [benchmarks/benchmark_generation_mamba_simple.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/benchmarks/benchmark_generation_mamba_simple.py)
- [档案与版本信息](../../sources/repos/repo-state-spaces-mamba.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
