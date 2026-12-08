---
type: entity
project_id: anvil-rt
institutions: [independent-maintainer]
tags: [repo, vla, edge-inference, quantization]
status: complete
updated: 2026-12-08
code: https://github.com/Aryan95614/anvil-rt
summary: "用 Rust、量化 CUDA 内核和分层模型精度在 8 GB Jetson Orin Nano Super 上运行 π₀.₅；作者分开报告设备计时和仿真配对回归。"
original:
  - ../../sources/repos/aryan95614_anvil_rt.md
sources:
  - ../../sources/repos/aryan95614_anvil_rt.md
related:
  - ../methods/vla.md
  - ../methods/ai-model-serving-inference.md
  - ../concepts/control-inference-frequency-decoupling.md
---

# Anvil-1 / anvil-rt：面向边缘设备的 π₀.₅ 推理运行时

**英文：** Anvil-1: Rust and CUDA Inference Runtime for π₀.₅

## 一句话定义

把 π₀.₅ 的视觉编码、语言视觉前缀和动作专家拆开选精度与实现，让现有策略在 8 GB Jetson 上推理，而不是重新训练另一个低参策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision–Language–Action | 根据图像、指令与状态产生动作 |
| W8A8 | 8-bit Weights and Activations | 视觉语言前缀使用的权重及激活量化路径 |
| TRT | TensorRT | Jetson 计时中的 SigLIP 视觉后端 |
| RTC | Real-Time Chunking | 运行时提供的动作块连续衔接接口 |

## 为什么重要

此项目由独立维护者 Aryan Dhawan 开发，不是 Physical Intelligence 官方运行时。

边缘端的难点不只是每次前向耗时，还包括统一内存、显存分配和模拟器或驱动是否同机运行。这里把纯推理、共机仿真以及跨任务配对回归分开，有利于判断优化值得迁移到哪一层。

## 核心机制

Jetson 路径用 TensorRT FP16 SigLIP 编码双路图像；PaliGemma 前缀使用分组尺度和 Hadamard 变换的 W8A8 路径，预先分配 KV 缓存；动作专家保留 BF16，并用 Euler 步进流匹配。输出是模型的归一化动作块，而不是电机命令。Rust CPU 与 Apple Silicon 路径和 Jetson CUDA 不共享性能数字。

```mermaid
flowchart LR
  Obs["图像、语言和本体观测"] --> Sig["SigLIP 图像编码"]
  Sig --> LM["量化视觉语言前缀与 KV 缓存"]
  LM --> Act["BF16 动作专家迭代去噪"]
  Act --> Out["归一化动作块"]
  Out --> Client["下游策略适配与控制"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  actor Op as 开发者
  participant CLI as brain-rt main.rs
  participant Env as device.rs
  participant Pi as Pi05 模型
  Op->>CLI: doctor 选择设备
  CLI->>Env: 检查设备能力
  Op->>CLI: run 指定权重和观测文件
  CLI->>Pi: Pi05 load 与前向动作生成
  Pi-->>CLI: 归一化动作块
  CLI-->>Op: JSON 或计时输出
```

## 工程实践

固定硬件、相机数、采样步数、checkpoint 与热身次数，再测 p50/p99、峰值内存和动作一致性。优先试 README 中不需模型权重的 `doctor`，再用仓库观测样本试 `run`；在机器人上使用前还需要动作解归一化、适配具体控制器并实测完整延迟。本次只做仓库、代码入口和公开记录静态核对，未构建、下载权重或运行模型。

## 评测与局限

- **纯推理：** 作者在 Orin Nano Super 的 100 动作块、双相机、5 步记录中报告 p50 323.44 ms、p99 327.77 ms、峰值统一内存 4,828 MiB。记录注明模拟器未运行，不能当机器人的端到端延迟。
- **配对仿真：** 2,000 个计划案例中有 1,936 对完成。5 步 W8A8 和 10 步 BF16 汇总分别为 58.47% 和 58.52%；作者报告总体通过 ±2 个百分点等效检验。对照同时改变精度与去噪步数，且只按完成配对计分；不能据此单独量化 INT8 影响，也不代表每个任务或真机等效。
- **许可与复现：** MIT 只覆盖发布的运行时代码；模型需检查上游许可。[W8T 权重固定版本](https://huggingface.co/Aryan95614/pi05-libero-anvil-w8t/tree/4c3aa296409a319717d49be624533cde2d9d2ff1) 的公开文件清单约 4.42 GB，其中模型文件约 4.38 GB，模型卡标注 Gemma 条款。公开列表不等于已下载或验证部署。

## 关联页面

- [VLA](../methods/vla.md)
- [模型推理与服务](../methods/ai-model-serving-inference.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)

## 参考来源

- [项目源码与作者评测归档](../../sources/repos/aryan95614_anvil_rt.md)

## 推荐继续阅读

- [作者的硬件优化记录](https://aryanlikestocode.com/writings/anvil-1)。
- [官方公开配对基准协议](https://github.com/Aryan95614/anvil-rt/blob/e76961367eec439fbf43179a4054d12db97460e8/brain/anvilbench/CLAIMS-AND-PROTOCOL.md)。
