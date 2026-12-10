---
type: entity
title: GPU Unlock
project_id: gpu-unlock
project: https://github.com/Zagitta/gpu-unlock
code: https://github.com/Zagitta/gpu-unlock
date: 2026-10-25
tags: [gpu, cuda, nvidia, performance, linux]
status: complete
summary: "GPU Unlock 是一个在 NVIDIA 驱动初始化前设置 SM speed-select 的 Linux 内核模块；Ampere 上游和 RTX 4090 Ada 移植均报告特定 FP16/BF16 指令吞吐提升，但不代表整应用等比例加速。"
updated: 2026-12-10
original: ../../sources/sites/gpu-unlock.md
related:
  - ./nvidia-cuda.md
  - ./tensorrt.md
sources:
  - ../../sources/sites/gpu-unlock.md
  - ../../sources/repos/zagitta-gpu-unlock.md
  - ../../sources/repos/justaresearcher-gpu-unlock-ada.md
---

# GPU Unlock

**GPU Unlock** 是一组 Linux 内核模块项目，在 NVIDIA 驱动接管 GPU 前调整特定 SM speed-select 配置，以改变部分张量指令的发射速率。截图中的 RTX 30 系列上游与 RTX 4090 Ada 移植属于两个仓库，结果不能合并为一个普遍性能承诺。

## 一句话定义

在驱动初始化前设置 GPU speed-select 寄存器，以尝试恢复部分 FP16/BF16 运算路径的指令吞吐。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SM | Streaming Multiprocessor | GPU 计算单元；该工具涉及其 speed-select 配置 |
| FP16 | 16-bit Floating Point | 部分基准所测的低精度矩阵输入格式 |
| BF16 | Brain Floating Point 16 | 与 FP16 类似的 16 位浮点格式，指数范围更大 |
| TF32 | TensorFloat-32 | Ampere 上 Tensor Core 支持的矩阵运算格式 |
| FLR | Function Level Reset | PCIe 设备级功能复位；上游模块在驱动绑定前执行 |

## 为什么重要：为什么值得关注

消费级显卡的实际表现不只由芯片峰值决定，某些输入/累加精度组合的指令发射速率也可能影响矩阵运算。GPU Unlock 提供了可审阅的 Linux 内核模块和用户基准，展示驱动加载前的寄存器配置对特定设备和工作负载的影响。

## 核心原理

两个仓库的共同流程是，在标准 NVIDIA 驱动初始化前运行特权内核模块，识别目标 PCI 设备，并尝试设置 speed-select 配置；随后通过复位与读回等步骤确认状态，再由未修改的 NVIDIA 驱动初始化 GPU。

- **Ampere 上游（Zagitta）**：README 说明其适用 GA102、GA103、GA104、GA106 的指定设备 ID，设置 SS0/SS1 后执行 FLR。仓库公布的 RTX 3090 Ti 8192³ GEMM 测试中，FP16 87.46→118.39、BF16 87.50→157.41、TF32 42.58→82.61 TFLOPS；数据不是统一适用于所有 RTX 30 卡的增幅。
- **Ada 移植（JustAResearcher）**：README 报告一张 RTX 4090 的 FP16/BF16 输入、FP32 累加指令吞吐约从 165 TF/s 到 331 TF/s。独立测试和报告同时显示，实际 GEMM 的收益随矩阵尺寸变化，并未支持“所有推理吞吐翻倍”。

## 工程实践

评估时分别记录显卡 PCI ID、驱动版本、内核版本、功耗上限、时钟状态、输入/累加精度和矩阵形状；对照官方仓库的检查项确认模块确实应用到目标卡，再用相同基准做多轮前后测量。指令级微基准、GEMM、完整推理应用是不同层级，不能互相替代。

## 局限与风险

- 性能收益依卡型、设备固件、功耗限制、精度和算子形状而变；部分 Ampere 报告显示模块流程完成但 BF16 仍处于半速。
- Ada 仓库明确指出 RTX 4090 核心收益来自有限硬件测试，尚不构成长期稳定性或广泛应用验证；4090D、4070 Ti SUPER、4060 Ti 16GB 等路径具有各自实验性边界。
- 这是以高权限内核模块和 GPU 寄存器配置为基础的非官方工具。运行前应审阅代码、确认设备与内核兼容性，并准备恢复启动配置。
- 图中“3090 算力暴涨 80%、4090 吞吐翻倍”省略了卡型、精度、功耗和测试层级。4090 指令发射率约 2 倍不能直接改写成 vLLM 或其他推理引擎普遍提速 2 倍。

## 源码运行时序图

入口：内核命令行 `gpu_unlock.targets=all`（或指定 PCI 地址），由 initramfs 中先于 `nvidia` 加载的内核模块 `gpu_unlock` 执行 `module_init(gpu_unlock_init)`（`kernel/gpu_unlock/main.c`）；安装入口为 `make install`。仓库无用户态主程序。

```mermaid
sequenceDiagram
    participant K as 内核 / initramfs
    participant M as main.c: gpu_unlock_init
    participant RC as recipes.c: gu_card_find
    participant FW as firmware_610.c: gpu_unlock_610_load_shared
    participant U as unlock_610.c: gpu_unlock_610_unlock
    participant G as GPU（BAR0 / FWSEC / GFW）
    participant N as nvidia 驱动
    K->>M: 加载模块（读取 targets 参数；为空则直接返回）
    M->>RC: next_supported -> gu_card_find(pdev->device)
    RC-->>M: 命中的 gu_card 配方（family / booter / privileged / host 写表）
    M->>FW: unlock_cards：为每张卡 load_shared（prepare_family、ensure_booter、ensure_loader）
    M->>U: async_schedule_domain(unlock_one)（pci_dev_lock，驱动已绑定则 -EBUSY）
    U->>G: unlock_transaction_claim / layout / dma（校验 PMC_BOOT_0 芯片号）
    U->>G: unlock_transaction_gfw、unlock_transaction_fwsec
    U->>G: publish_signature -> run_privileged_writes -> restore_stock_signature
    U->>G: run_host_writes（write_selector 写 FEAT SS0/SS1 并读回）
    U->>G: unlock_transaction_reset（pcie_flr，等待 BAR / GFW 恢复）
    U->>U: unlock_transaction_unwind（释放 DMA 缓冲）
    U-->>M: ret（成功则 card->unlocked=true）
    M->>K: register_pm_notifier(gpu_unlock_pm_notify)
    K->>N: 之后加载未修改的 nvidia 驱动
    Note over M,U: PM_POST_SUSPEND 时 unlock_again -> gpu_unlock_610_unlock(resume=true)，仅当卡已绑定 nvidia
```

图依据：Zagitta/gpu-unlock@7eb51bc，读过 `README.md`、`docs/How Ampere was unlocked.md`（开头）、`kernel/gpu_unlock/main.c`、`unlock_610.c`（`gpu_unlock_610_unlock` 主流程、`write_selector`、`run_host_writes`、`unlock_transaction_reset`）、`firmware_610.c`（`gpu_unlock_610_load_shared`）、`recipes.c`（SS0/SS1 写表片段）。各 `unlock_transaction_*` 内部细节、`falcon.c`、`vbios_610.c`、`prep_610.c`、`firmware/*.py` 未读，未画。

## 关联页面

- [NVIDIA CUDA](./nvidia-cuda.md) — GPU 计算与软件栈基础
- [TensorRT](./tensorrt.md) — NVIDIA 推理运行时；应用性能需单独实测
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：关注底层 SM speed-select 寄存器配置对低精度张量指令吞吐与推理计算性能的影响。
- [AI Model Compression and Inference Optimization · AI 模型压缩与推理优化](../methods/ai-model-compression.md)：聚焦 FP16 与 BF16 等低精度矩阵运算在消费级 GPU 上的实际硬件执行效率。

## 参考来源

- [GPU Unlock 官方项目入口与主张核对](../../sources/sites/gpu-unlock.md)
- [Zagitta/gpu-unlock 上游仓库](../../sources/repos/zagitta-gpu-unlock.md)
- [JustAResearcher/gpu-unlock-ada Ada 移植](../../sources/repos/justaresearcher-gpu-unlock-ada.md)
- 源码核对（2026-11-02）：Zagitta/gpu-unlock@7eb51bc，读过 README.md、docs/How Ampere was unlocked.md、kernel/gpu_unlock/main.c、unlock_610.c、firmware_610.c、recipes.c（部分）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [Ampere 上游 README 与兼容性报告](https://github.com/Zagitta/gpu-unlock)
- [Ada / RTX 4090 实测说明与限制](https://github.com/JustAResearcher/gpu-unlock-ada)
