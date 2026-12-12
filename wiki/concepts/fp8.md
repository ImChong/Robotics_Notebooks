---
type: concept
tags: [quantization, inference, deployment, training, hardware, tensorrt]
status: complete
updated: 2026-12-12
summary: "FP8 是面向深度学习训练与推理的 8 位浮点交换格式，通过 E4M3（高精度、窄范围）与 E5M2（宽范围、低精度）双编码分工，在保持接近 16 位精度的同时将权重/激活带宽减半，广泛用于端侧 VLA 与大模型量化加速。"
original:
  - ../../sources/papers/fp8_formats_deep_learning_2022.md
sources:
  - ../../sources/papers/fp8_formats_deep_learning_2022.md
related:
  - ../methods/vla.md
  - ../queries/vla-deployment-guide.md
  - ../comparisons/robot-policy-deployment-dev-board-selection.md
  - ../entities/nvidia-jetson.md
  - ../entities/apxinf.md
  - ../entities/tensorrt.md
  - ../entities/paper-abot-world-0.md
---

# FP8（8-bit Floating Point，8 位浮点格式）

**FP8** 是面向深度学习训练与推理的 **8 位二进制浮点交换格式**，由 **E4M3**（4 位指数、3 位尾数）与 **E5M2**（5 位指数、2 位尾数）两种互补编码组成。

## 一句话定义

FP8 用 8 位浮点（E4M3 管精度、E5M2 管动态范围）替代 16 位（FP16/BF16）存储与计算，在不显著损失模型质量的前提下将张量内存与带宽减半，并兼顾比定点 INT8 更稳健的异常值表达能力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FP8 | 8-bit Floating Point | 8 位浮点格式，包含 E4M3 与 E5M2 两种标准编码 |
| E4M3 | 4-bit Exponent, 3-bit Mantissa | 1 位符号 + 4 位指数 + 3 位尾数，精度更高，常用于权重与激活 |
| E5M2 | 5-bit Exponent, 2-bit Mantissa | 1 位符号 + 5 位指数 + 2 位尾数，动态范围更宽，常用于梯度 |
| BF16 | Brain Floating Point 16 | 1 位符号 + 8 位指数 + 7 位尾数，大模型训练/推理常用 16 位基线 |
| PTQ | Post-Training Quantization | 训练后量化，无需从头重训即可将 BF16/FP16 模型压至 FP8 |

## 为什么重要

- **端侧 VLA 与世界模型实时控制的关键杠杆**：在机器人端侧部署数十亿参数 VLA（如 π₀.₅）或实时世界模型时，BF16 推理常受显存带宽限制；在支持 FP8 Tensor Core 的平台（如 NVIDIA Jetson AGX Thor）上，FP8 可显著压缩单步推理延迟。
- **克服纯 FP16 溢出与 INT8 精度崩塌**：部分基于 BF16 预训练的策略模型（如 π₀.₅ 的 Gemma 注意力层）转纯 FP16 易溢出，转定点 INT8 对长尾激活敏感；FP8 的指数位能保留动态范围，适合作为 BF16 模型的低比特量化目标。

## 核心原理

### 1. E4M3 与 E5M2 编码规范（arXiv:2209.05433 Table 1）

| 属性 | E4M3 | E5M2 |
|------|------|------|
| 位宽分配（S.E.M） | 1.4.3 | 1.5.2 |
| 指数偏置（Exponent bias） | 7 | 15（与 IEEE FP16 一致） |
| 无穷大（Infinities） | 不表示（扩展最大正规数） | `S.11111.00₂`（遵循 IEEE 754） |
| NaN 编码 | 单一编码 `S.1111.111₂` | `S.11111.{01, 10, 11}₂` |
| 最大正规数（Max normal） | `1.75 × 2⁸ = 448` | `1.75 × 2¹⁵ = 57,344` |
| 最小正规数（Min normal） | `2⁻⁶` | `2⁻¹⁴` |
| 最小次正规数（Min subnorm） | `2⁻⁹` | `2⁻¹⁶` |
| 典型分工 | 前向权重与激活 | 反向梯度（需更宽动态范围） |

### 2. 数值格式横向对比（训练与推理选型）

| 格式 | 位宽 | 动态范围特性 | 相对定位与常见场景 |
|------|------|--------------|------------------|
| **BF16** | 16 bit | 指数 8 位（与 FP32 同宽），动态范围极宽 | 现代大模型与 VLA 预训练/端侧精度基线 |
| **FP16** | 16 bit | 指数 5 位（最大 65,504），易在深层注意力溢出 | 传统感知与扩散模型端侧加速 |
| **FP8 (E4M3/E5M2)** | 8 bit | 非线性浮点采样，保留指数动态范围 | Hopper/Blackwell/Jetson Thor 训推加速与 PTQ |
| **INT8** | 8 bit | 均匀定点线性量化，对异常值敏感 | 无 FP8 硬件平台（如 Jetson Orin）的推理加速 |

```mermaid
flowchart LR
  BF16["BF16 基线权重与激活"] --> Scale["Per-Tensor 缩放因子校准"]
  Scale --> Fwd["前向计算：E4M3（高尾数精度）"]
  Scale --> Bwd["反向梯度：E5M2（宽指数范围）"]
  Fwd --> Engine["TensorRT / 定制 CUDA 算子执行"]
```

## 工程实践（机器人与具身智能部署实测）

- **端侧 VLA（Jetson AGX Thor）**：
  - 在 [VLA 部署指南](../queries/vla-deployment-guide.md) 汇总的官方 ModelOpt + TensorRT 实测中（AGX Thor JetPack 7.2，`pi05_libero`，H=10）：PyTorch BF16 约 **132 ms**，TensorRT FP8 约 **54 ms**（≈2.4× 加速，余弦相似度 ~0.9995），FP8 + NVFP4 约 **49 ms**。
  - 在 [APXInf](../entities/apxinf.md) 实测中（Jetson AGX Thor，两视图 224×224、10 flow step）：BF16 **72.45 ms** vs FP8 **41.16 ms**（加 onestep 剪枝 **26.32 ms**），LIBERO-10 成功率 **92.2%**（BF16 为 92.8%）。
- **硬件代际硬约束**：**Jetson Orin 系列没有 FP8 Tensor Core**，在 Orin 上部署低比特推理仍需退回 FP16 或经校准的 INT8（见 [机器人策略部署开发板选型](../comparisons/robot-policy-deployment-dev-board-selection.md) 与 [NVIDIA Jetson](../entities/nvidia-jetson.md)）。
- **大模型与世界模型服务**：[ABot-World-0](../entities/paper-abot-world-0.md) 将 FP8 作为质量向默认推理精度；[OmniEdu](../entities/paper-omniedu.md) 等开放模型同时提供 BF16 与 FP8 量化权重以适配不同显存预算。

## 常见误区或局限

- **误区「所有 GPU/Jetson 都能直接跑 FP8 加速」**：FP8 原生硬件加速依赖 Hopper/Ada/Blackwell 或 Jetson Thor 架构的 Tensor Core；在 Orin 等老一代硬件上强制 FP8 无法获得加速收益。
- **误区「FP8 无需校准即可直接部署」**：PTQ 部署时仍需基于代表性校准数据确定 per-tensor 缩放因子，且量化后应在目标任务（如机器人真机/仿真闭环）重测成功率回归。
- **误区「FP8 训练完全免调参」**：虽然标准架构在合理缩放策略下可匹配 16 位训练精度，但异常值极端的任务仍需配合延迟缩放（delayed scaling）或局部保留 BF16/FP32 归约。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md) — 端侧 VLA 推理延迟与 FP8 加速案例
- [VLA 部署指南](../queries/vla-deployment-guide.md) — BF16 → FP8 → FP8+NVFP4 官方实测链路
- [机器人策略部署开发板选型](../comparisons/robot-policy-deployment-dev-board-selection.md) — Orin（无 FP8）与 Thor（FP8）硬件边界对比
- [NVIDIA Jetson](../entities/nvidia-jetson.md) — Jetson 平台代际与推理精度支持矩阵
- [APXInf](../entities/apxinf.md) — Thor 平台 FP8 VLA 推理引擎实测
- [TensorRT](../entities/tensorrt.md) — ModelOpt + TensorRT 引擎 FP8 编译链路
- [ABot-World-0](../entities/paper-abot-world-0.md) — 世界模型默认 FP8 推理精度配置

## 参考来源

- [FP8 Formats for Deep Learning（arXiv:2209.05433 原文核对）](../../sources/papers/fp8_formats_deep_learning_2022.md)
- [VLA 部署指南（库内实测汇总）](../queries/vla-deployment-guide.md)
- [机器人策略部署开发板选型（库内硬件对比）](../comparisons/robot-policy-deployment-dev-board-selection.md)

## 推荐继续阅读

- Micikevicius et al., *FP8 Formats for Deep Learning* (2022, arXiv:2209.05433) — E4M3/E5M2 二进制编码规范与 175B 模型训练/PTQ 验证
- [VLA 部署指南](../queries/vla-deployment-guide.md) — 端侧 VLA 从 BF16 到 FP8 / NVFP4 的 TensorRT 导出实测流程
