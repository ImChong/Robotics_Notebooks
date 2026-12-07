---
project_id: rldx-1
type: entity
tags: [vla, manipulation, lerobot, diffusion, flow-matching, qwen3-vl, tactile, action-chunking, humanoid, repo, huggingface, rlwrld, kaist]
status: complete
arxiv: "2605.03269"
project: https://rlwrld.ai/rldx-1
code: https://github.com/RLWRLD/RLDX-1
updated: 2026-12-07
original:
  - ../../sources/papers/rldx_1_arxiv_2605_03269.md
  - ../../sources/repos/rldx-1.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ./lerobot.md
  - ../methods/action-chunking.md
  - ../methods/star-vla.md
  - ../methods/diffusion-policy.md
  - ../concepts/lora.md
  - ./paper-harness-vla.md
  - ./all-hands-up.md
  - ./dexbench.md
sources:
  - ../../sources/papers/rldx_1_arxiv_2605_03269.md
  - ../../sources/repos/rldx-1.md
  - ../../sources/sites/allhandsup-org.md
  - ../../sources/sites/dexbench-org.md
summary: "RLDX-1 是 RLWRLD 与 KAIST 开源的灵巧操作 VLA：Qwen3-VL 8B（Layer 18 + 64 cognition tokens）+ MSAT 多流流匹配动作头，集成 STSS 运动模块、因果长时记忆与触觉/力矩物理流，配合合成数据一致性过滤、三阶段训练（含 RECAP RL）与静态图/融合核/RTC 推理栈。"
---

# RLDX-1

**RLDX-1** 是瑞沃世界（RLWRLD）与韩国科学技术院（KAIST）联合提出的面向类人**灵巧操作**的 **Vision-Language-Action（VLA）** 开源模型与代码库（技术报告见 [arXiv:2605.03269](https://arxiv.org/abs/2605.03269) v2，代码仓已演进至 **RLDX-1.1** `v1.1.0`）。在继承大规模 VLM 语义理解与泛化能力（versatile intelligence）的同时，通过 **Multi-Stream Action Transformer（MSAT）**、三阶段训练与三大可插拔功能模块，把「运动感知、长时记忆、接触物理传感」显式接进策略；推理侧通过 **静态 CUDA 图捕获、short-prefill 手工融合算子与 Real-Time Chunking（RTC）** 将全模态模型推至实时控制频率。

## 一句话定义

用 **多流联合注意力的流匹配动作头（MSAT）** 将认知（VLM + 因果长时记忆）、物理传感（触觉/关节力矩）与连续动作生成统一在同一套 VLA 中，依托 **预训练 → 功能扩展中训 → 自适应采数/RECAP RL 后训练** 与一致性过滤的合成数据补足高自由度灵巧操作，并用静态图与算子融合把推理延迟压到数十毫秒级。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，RLDX-1 基于 Qwen3-VL 8B 微调得到 RLDX-1-VLM |
| MSAT | Multi-Stream Action Transformer | 扩展 MM-DiT 的多流流匹配动作头（C 认知流、A 状态/动作流、可选 P 物理流） |
| STSS | Space-Time Self-Similarity | 时空自相似模块，嵌入 ViT 第 9 层残差捕捉跨帧运动动力学 |
| RTC | Real-Time Chunking | 实时分块执行，支持免训练 `guided` 与训练态 `trained` 前缀拼接 |
| IDM | Inverse Dynamics Model | 逆动力学模型（0.1B SigLIP-2 DiT），用于给生成视频标注伪动作标签 |
| RECAP | Reinforcement Learning with Experience-Conditioned Advantage Prediction | 解耦文本价值 critic 与优势条件策略微调的离线/迭代 RL 后训练框架 |
| BoN | Best-of-N | 测试时多样本采样并由 IQL Q-critic 择优执行 |
| LoRA | Low-Rank Adaptation | 低秩增量微调，用于低显存下游任务适配与 RECAP critic 训练 |

## 为什么重要

- **在通用语义之外补齐三大操作能力**：动态环境中的运动速度自适应（如变速传送带）、遮挡与跨阶段长程记忆（如猜壳/换杯）以及视觉无法分辨的接触力/重量反馈（如插头对位、易碎鸡蛋抓放与倒水停手），在 ALLEX 48-DoF 真机四项功能任务上达到 **86.8%** 平均成功率（$\pi_{0.5}$ 39.1%、GR00T N1.6 44.8%）。
- **模块化功能增量与跨本体槽位**：运动、记忆与物理传感流可按任务独立开关或对齐微调，配合 **36 个 `EmbodimentTag` 槽位** 与预训练中每批路由 256 条样本的 **embodiment-agnostic 共享头**，兼顾 [LeRobot](./lerobot.md) v2.1 生态兼容与新本体快速迁移。
- **合成数据 + 实时推理系统闭环**：不仅用视频生成 + IDM + V-JEPA2 运动一致性过滤解决高自由度人形数据稀缺，还在推理侧完整拆解了 short-prefill 场景下 `torch.compile` 图碎片与 HBM 往返瓶颈，给出工程可复用的静态图与融合算子方案。

## 核心原理与流程总览

RLDX-1（基础版 **6.6B** 参数，全功能扩展版 **7.8B** 参数，bf16）由 **时间感知视觉-语言骨干（RLDX-1-VLM）** 与 **多流流匹配动作模型（MSAT）** 两部分组成：

1. **VLM 骨干与 Cognition Tokens（§2.1）**：基于 **Qwen3-VL 8B**，使用三类机器人轨迹 VQA 数据（末端-目标空间关系、中间子任务、当前帧低层动作关联）微调得到 `RLDX-1-VLM`。输入序列拼接图像（经 `smart_resize` 至每帧 $\le 64$ token）、文本指令与 **64 个可学习 cognition tokens** $q$；提取 **Layer 18**（中层，兼顾视觉定位与语义抽象）的 cognition token 隐状态 $h_t$，避免末层过度偏向纯语言生成。
2. **三大功能扩展模块（§2.1–2.2）**：
   - **运动感知（Motion Awareness）**：输入 4 帧历史观测（相对偏移 $\{-6, -4, -2, 0\}$），在 27 层 ViT 第 **9 层**（约 30% 深度）残差接入 **STSS** 编码器捕捉局部时空相关性；在 LLM 第 **4 层**（保留 Qwen3-VL 前 4 层 DeepStack 多尺度视觉融合）之后将历史帧隐藏状态平均池化压缩为单个 context token，大幅降低推理算量。
   - **长时记忆（Long-Term Memory）**：在 VLM 之后挂载轻量因果 Transformer $M_\theta$，每隔动作 chunk 跨度 $H+1$ 缓存最近 $n_{\mathrm{mem}}=3$ 个 cognition 特征形成队列 $Q_t = [h_{t-3H}, h_{t-2H}, h_{t-H}]$，与 $h_t$ 因果拼接输出记忆特征 $m_t$（ALLEX $H+1=40$ 覆盖 120 步历史；FR3 $H+1=16$ 覆盖 48 步历史）。
   - **物理传感（Physical Sensing）**：在 MSAT 中新增独立的 **Physics（P）流** 接入关节力矩或 AnySkin 触觉信号 $p_t$，通过联合自注意力与认知/动作流耦合；无物理传感器的本体可直接屏蔽 P 流注意力。训练时除动作流匹配外，P 流还联合去噪预测未来 $L=H+1$ 步物理信号 $p_{t+1:t+L}$ 以内化接触动力学。
3. **MSAT 多流流匹配动作头（§2.2）**：将 MM-DiT 扩展至动作生成，包含 4 层双流/三流块（C、A 与可选 P 各自独立归一化与 QKV 投影后拼接做联合自注意力）和 8 层单流/双流块（C-A 合并，可选 P 独立）。A 流采用 **RoPE** 编码动作序列相对位置，流匹配时间步 $\tau \in [0, 1]$ 经正弦编码 + MLP 作为 **in-context token** 拼入 A 序列（替代 adaLN），块内采用 **RMSNorm（含 Q/K norm）+ SwiGLU**。训练最小化速度场预测损失 $\mathbb{E}\|u_\theta(a_{t:t+H}^\tau, \tau, c_t) - (a_{t:t+H} - \epsilon)\|_2^2$，推理默认用 4 步 Euler 积分。
4. **合成数据增强与一致性过滤（§3.3, App. B.3）**：针对高自由度灵巧操作稀缺场景，先以 VLM 改写任务指令、**FLUX.2-dev**（Canny 条件 I2I）与 **Cosmos-Transfer2.5-2B**（V2V）增强场景纹理，再用微调后的 **Cosmos-Predict2-14B**（GR-1）与 **Cosmos-Predict2.5-2B**（ALLEX）生成 93 帧视频，由 **0.1B SigLIP-2 DiT** 逆动力学模型（IDM）标注动作；最后经 Gemini API 质量评分与 **V-JEPA2 交叉注意力探针**（对比仿真重放视频与生成视频的运动一致性）筛选样本。

```mermaid
flowchart TB
  subgraph obs [观测与条件输入]
    V["多帧多视角图像 (smart_resize <= 64 tokens/帧)"]
    L[语言指令]
    S["本体状态 (max_state_dim=64)"]
    P["可选触觉与关节力矩 (Physics)"]
  end
  subgraph backbone [RLDX-1-VLM 与历史记忆]
    VIT["ViT + 第9层残差 STSS 运动模块"]
    LLM["Qwen3-VL 8B (第4层后压缩历史帧为单 token)"]
    COG["Layer 18 提取 64 Cognition Tokens"]
    MEM["可选因果记忆 Transformer (队列 n_mem=3)"]
  end
  subgraph head [MSAT 多流流匹配动作头]
    MSAT["4层多流块 + 8层合并流块 (C / A+RoPE / 可选 P)"]
    DEC["Per-Embodiment MLP 解码器"]
  end
  V --> VIT --> LLM --> COG
  L --> LLM
  COG --> MEM
  COG --> MSAT
  MEM --> MSAT
  S --> MSAT
  P --> MSAT
  MSAT --> DEC --> A["动作 Chunk (H+1 步) + 未来物理信号预测"]
```

## 源码运行时序图

入口：训练 `uv run torchrun --nproc_per_node=<N_GPUS> rldx/experiment/launch_train.py --base-model-path RLWRLD/RLDX-1.1-PT data:paths --data.paths <PATH> --modality-config-path <MODALITY_CFG>`；推理服务 `uv run python rldx/eval/run_rldx_server.py --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA --embodiment-tag GENERAL_EMBODIMENT`；仿真评测 `python rldx/eval/rollout_policy.py --policy-client-host 127.0.0.1 --policy-client-port 5555 --env-name <ENV_ID>`。

```mermaid
sequenceDiagram
  autonumber
  participant LT as launch_train.py
  participant Exp as experiment.py run
  participant DF as DatasetFactory
  participant TR as TrainingRuntime
  participant Mod as RLDX + MSAT
  participant Srv as run_rldx_server.py + PolicyServer
  participant Pol as RLDXPolicy + InferenceRuntime
  participant Sim as rollout_policy.py + GymEnv

  LT->>Exp: 解析 TrainArgs 与 modality.json 后调用 run
  Exp->>DF: build 构造 LeRobotShardSource 与 ShardedMixtureDataset
  DF-->>Exp: 返回 ShardedMixtureDataset
  loop 每个训练 step
    TR->>Mod: RLDX.forward 经 VTCQwen3VLBackbone 与 MSAT 计算流匹配损失
    Mod-->>TR: 返回 TrainingOutput 并执行反向传播与检查点保存
  end
  Srv->>Pol: load_policy 载入 RLDX.from_pretrained 与 InferenceRuntime
  Srv->>Srv: 绑定 ZeroMQ REP 并按需执行 warm_up 图捕获
  loop 每个仿真回合步
    Sim->>Srv: PolicyClient.get_action 发送观测与 RTC 或 memory 选项
    Srv->>Pol: 分发至 RLDXPolicy.get_action 与 execute
    Pol->>Mod: RLDX.get_action 运行骨干与多步 Euler 或引导去噪
    Mod-->>Sim: 返回动作 chunk 经 env.step 执行并写 mp4 与 CSV
  end
```

图依据：`RLWRLD/RLDX-1@021f776`（2026-12-07 核对），通读 `README.md`、`docs/training.md`、`docs/inference_server.md`、`docs/evaluation.md`、`rldx/experiment/launch_train.py`、`rldx/experiment/experiment.py`、`rldx/data/dataset/factory.py`、`rldx/runtime/training.py`、`rldx/eval/run_rldx_server.py`、`rldx/serving/policy.py`、`rldx/serving/server.py`、`rldx/runtime/inference.py`、`rldx/model/core/rldx.py` 与 `rldx/eval/rollout_policy.py`（上游已演进至 RLDX-1.1，兼容加载 RLDX-1 检查点）；未下载权重或运行训练与仿真评测。

## 实验与评测

基于技术报告（arXiv:2605.03269v2 §6 与 Appendix G）及官方仓库 `RLDX-1.1` 复测结果：

### 1. 仿真基准对比（成功率 %）

| 基准 | $\pi_{0.5}$ | GR00T N1.6 | RLDX-1（论文 Table 1） | RLDX-1.1（仓库 README 复测） |
|---|---|---|---|---|
| LIBERO (Avg) | 96.9 | 96.7 | **97.8**（Short 98.6 / Long 95.3） | **97.9** |
| LIBERO-Plus（10,300 扰动任务） | 86.5 | 72.6 | **86.7** | — |
| SIMPLER Google-VM / Google-VA | 72.7 / 68.4 | 76.1 / 57.1 | **81.5 / 77.4** | — |
| SIMPLER WidowX | 46.9 | 57.1 | **71.9** | — |
| RoboCasa Kitchen（24 任务） | 62.1（复测 70.1） | 66.2（N1.7 64.8） | **70.6**（复测 70.8） | **72.3** |
| GR-1 Tabletop（24 任务） | 48.0（复测 43.3） | 47.6（N1.7 40.2） | **58.7**（复测 58.9） | **60.3**（IMG 版 60.6） |
| RoboCasa365 (Avg) | 16.9 | 26.9（N1.7 24.6） | **32.1**（Atomic-S 67.3 / Comp-S 19.0 / Comp-U 5.6） | **40.2** |

> 论文指出 RLDX-1 预训练未使用任何 RoboCasa 仿真数据，却在 RoboCasa365 复合任务（Comp-S / Comp-U）上超越含仿真预训练数据的 GR00T N1.6。同机构 [DexBench](./dexbench.md) 为工业任务规格，并非上述公开数字的评测入口。

### 2. 真机实验（OpenArm / ALLEX / Franka Research 3）

- **OpenArm + Inspire Hands（28-DoF，通用泛化，Fig. 14）：** Basic PnP 50.0%、Directional PnP (Shelf) **70.8%** / (Dish Rack) **68.8%**、Unseen Object **54.2%**（$\pi_{0.5}$ 37.5%）、Unseen Task **54.2%**（$\pi_{0.5}$ 45.8%）、Object Grounding **87.5%**（GR00T N1.6 仅 33.3%）。
- **ALLEX 上半身人形（48-DoF，电流估计全关节力矩，Fig. 16）：** 四项功能任务平均 **86.8%**（$\pi_{0.5}$ 39.1%、GR00T N1.6 44.8%）：Conveyor PnP **87.5%**（可见速度 100%，未知插值速度 75%）、Object-in-Box Selection **91.7%**、Card Slide-and-Pick 进度分 **97.2**、Pot-to-Cup Pouring 进度分 **70.8**。
- **Franka Research 3（7-DoF + AnySkin 15 维触觉 + 7 维力矩，Fig. 18）：** 六项任务平均 **68.5%**（$\pi_{0.5}$ 37.0%、GR00T N1.6 31.6%）：Spin Tracking **97.9%**、Pong Game **81.5%**、Cup Swapping **45.8%**、Shell Game **91.7%**、Plug Insertion **33.3%**（基线 16.7%–20.8%）、Egg PnP **61.1%**。

### 3. 关键消融结论（§6.5 & App. C–E）

- **VLM 特征层与 VQA 微调：** RoboCasa Kitchen 上 Layer 18 达 **60.9%**，优于过浅的 Layer 8（51.1%）和过深的 Layer 28（56.3%）；移除机器人 VQA 微调跌至 **57.5%**。
- **合成数据缩放：** GR-1 Tabletop 上保持真实与合成 1:1 采样并把合成数据池从 0% 扩至 100%，成功率由 **41.0%** 稳步升至 **50.1%**；ALLEX 倒水抓取子任务协同微调从 **66.7%** 升至 **83.3%**（Table 9）。
- **RECAP RL 迭代精调：** 在 ALLEX 拧灯泡任务上，用 `gemma3-4b-it`（LoRA $r=128$）作文本数值 critic 进行 3 轮 RECAP，回合长度由 BC 的 $1056\pm 326$ 帧（$12.7\pm 3.0$ 次尝试）降至 **$353\pm 22$ 帧（$4.1\pm 0.3$ 次尝试）**，超越人类遥操作基线。

## 工程实践

### 三阶段训练与超参数（§4 & `docs/training.md`）

```mermaid
flowchart LR
  PT["Pre-training: 1.5M 轨迹 / 100K步 / bs=8192 / 64xH200 195h"] --> MT["Mid-training: ALLEX(5:5)与FR3(8:2) / 25K步 / 2K步对齐warmup"]
  MT --> FT["Post-training: 自适应采数 + 任务微调 / 可选 RECAP RL"]
```

- **数据集契约（LeRobot v2.1 + `meta/modality.json`）：** 训练器启动由 `rldx/experiment/launch_train.py` 强制校验每个数据集目录下存在 `meta/modality.json`，用以将扁平 `observation.state` / `action` 切片映射至 `MODALITY_CONFIGS` 声明的具身关节组；`max_state_dim = 64`、`max_action_dim = 64`。
- **CLI 与功能开关（`v1.1.0` `tyro` 子命令）：** 通过 `data:paths` / `data:mix` 指定数据源，用 `memory:on`、`motion:on`、`physics:on`、`action-model-lora:on`、`backbone-lora:on` 按需启停。注意 `RLDX-1.1-PT`（视频输入）匹配 `--video-length 4`，而 `RLDX-1.1-PT-IMG`（单帧图像）匹配 `--video-length 1`。
- **低显存 PEFT 微调取舍（Table 6, RoboCasa Kitchen）：**

| VLM 顶层 4 层 | Action Model | 可训练参数 | Batch=32 显存 | Batch=1 显存 | 成功率 |
|---|---|---|---|---|---|
| Full FT | Full FT | 2,376.0M | 87.10 GiB | 56.77 GiB | **62.67%** |
| Full FT | LoRA (rank=64) | 1,150.5M | 76.60 GiB | 37.20 GiB | **62.67%** |
| LoRA (rank=64) | LoRA (rank=64) | 397.8M (5.72%) | 35.93 GiB | **23.71 GiB** | 55.33% |
| Frozen | LoRA (rank=64) | 378.4M | 27.48 GiB | 23.31 GiB | 36.42% |

> 若单卡 24 GB 显存微调，需对顶层 4 层与 Action Model 同时开 [LoRA](../concepts/lora.md)（rank=64，Batch=1 约 23.71 GiB）；切忌完全冻结 VLM 骨干，否则新分布任务成功率大幅坍塌。

### 推理优化、RTC 与部署栈（§5 & `docs/inference_server.md` / `docs/optimization.md`）

- **双进程隔离部署：** 为避免训练栈（`torch==2.7 + flash-attn`）与仿真器（`mujoco / robosuite`）依赖冲突，推理服务 `rldx/eval/run_rldx_server.py` 与 `rollout_policy.py` 或真机驱动通过 **ZeroMQ REQ/REP + msgpack** 通信；进程内可直接调用 `rldx.serving.policy.load_policy`。
- **静态图与手工融合算子：** 论文将依赖配置的 RoPE 与注意力掩码移出前向过程预计算以捕获单一 CUDA Graph，并针对 short-prefill  workload 手工实现 `fused_vision_attention`、`fused_llm_attention`、`fused_memory_attention`、`fused_add2/3_rmsnorm`、`grouped_swiglu` 等核，在 RTX 5090（ALLEX 全模态配置）上把延迟从 PyTorch Eager **71.2 ms** 降至 **43.7 ms**（1.63× 加速，>22 Hz）。
- **RLDX-1.1（`v1.1.0`）工程升级：**
  - `--runtime-profile` 预设覆盖 `compile`、`eager`、`any:bf16`、`any:fp8`、`thor:nvfp4(-mix)`、`gb10:nvfp4(-mix)`（需配合 `limits:on` 绑定最大 batch 与指令长度以捕获分形状 CUDA Graph），RTX 5090 上 RoboCasa 推理最快降至 **20.2 ms**（3.7×），Jetson Thor 支持 **86 ms**；
  - `mask_padded_action_dims=True` 在训练与推理时将未使用的填充动作维置零，13-DoF 真机关节指令抖动（reversals/s）降低 **33%–57%**；
  - 宿主侧输入规划（`rldx/planner/`）、异步 H2D 传输（`rldx/transport/`）、选择性视频解码与 SwiGLU 隐藏宽零填充（10,922→10,928 对齐 Tensor Core）使 H200×8 训练吞吐提升 **2.27×**（338 → 767 samples/s）。

## 局限与常见误区

- **高难接触与长程未见组合仍有明显天花板：** 即使加入触觉与力矩流，真机遮挡插头插入（Plug Insertion）成功率仍仅 **33.3%**，Cup Swapping 仅 **45.8%**；RoboCasa365 上 **Composite-Unseen** 仅 **5.6%**（v1.0）。
- **RTC 与长时记忆检查点在服务期互斥：** `RLDXPolicy` / `run_rldx_server.py` 明确禁止对启用 `memory` 的检查点开启 `rtc:guided` 或 `rtc:trained`（代码直接抛出 `ValueError`），因为记忆模块假设按固定 `stride` 间隔缓存快照，而 RTC 会引入变长延迟步。
- **测试时 Best-of-N 采样对收敛策略可能有害：** 附录 E 表明温度 $T=1.5$ 的 BoN（$N=8$）虽能显著提升欠收敛 $\text{RECAP}_1$，但会因随机扰动偏离最优解而使 $\text{RECAP}_2$ / $\text{RECAP}_3$ 平均尝试次数分别劣化 $+2.3$ / $+2.2$ 次。
- **开源边界与数据不可复现：** 代码仓库以 **Apache 2.0** 开源，但模型权重受 **RLWRLD 非商用许可** 约束（商用前须核对 HF 上各权重 `LICENSE.md`）；且论文自采 ALLEX/FR3 物理传感器数据集、视频生成及一致性过滤管线独立脚本未在仓库中公开。
- **硬件依赖与版本兼容：** `v1.1.0` 兼容加载 RLDX-1 权重（`config.json` v1 自动沿用未掩码配置），但 RLDX-1 旧代码无法读取 v1.1 的 v2 配置；此外，20.2 ms 延迟依赖 RTX 5090 / GB10 + `nvfp4` 预设与 `limits:on`，非 Blackwell 架构需退回 `any:bf16` / `any:fp8` 或 `compile` 档位。

## 参考来源

- [RLDX-1 Technical Report（arXiv:2605.03269）归档](../../sources/papers/rldx_1_arxiv_2605_03269.md) — 论文全文（v2，pp.1–55）核心架构、数据管线、三阶段训练与实验消融核对
- [RLDX-1 仓库归档](../../sources/repos/rldx-1.md) — `RLWRLD/RLDX-1@021f776`（`v1.1.0`）代码与官方文档核对
- [All Hands Up 站点归档](../../sources/sites/allhandsup-org.md) — 同机构灵巧手硬件对比档案
- [DexBench 站点归档](../../sources/sites/dexbench-org.md) — 同机构工业灵巧任务规范
- [RLDX-1 GitHub 仓库](https://github.com/RLWRLD/RLDX-1) — `README.md`、`docs/architecture.md` / `training.md` / `inference_server.md` / `optimization.md` / `evaluation.md`

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md) — VLA 总览与典型路线
- [Manipulation（操作任务）](../tasks/manipulation.md) — 灵巧操作任务层定位
- [LeRobot](../entities/lerobot.md) — 数据格式与具身工具链
- [StarVLA](../methods/star-vla.md) — 同 Qwen3-VL 生态下的另一 VLA 极简路线对照
- [Action Chunking](../methods/action-chunking.md) — 与 RTC / 分块推理相关的控制接口
- [Diffusion Policy](../methods/diffusion-policy.md) — 扩散式动作建模背景
- [LoRA](../concepts/lora.md) — 低秩增量微调在动作头与 VLM 顶层适配中的显存/精度权衡
- [Harness VLA](./paper-harness-vla.md) — RoboCasa365 上将 RLDX-1 作冻结 `vla_act` 后端（arXiv:2607.08448）
- [All Hands Up](./all-hands-up.md) — 同机构腕装灵巧手档案与 Type 1/Type 2 选型
- [DexBench](./dexbench.md) — 同机构工业灵巧任务规格；公开评测不在该套件上

## 推荐继续阅读

- [RLDX-1 Technical Report（arXiv）](https://arxiv.org/abs/2605.03269)
- [项目主页](https://rlwrld.ai/rldx-1)
- [RLDX-1.1 Hugging Face 模型集合](https://huggingface.co/collections/RLWRLD/rldx-11)
