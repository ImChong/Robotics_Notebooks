---
type: entity
tags: [vla, dexmal, flow-matching, foundation-model, manipulation, navigation, cross-embodiment, open-world, open-source, china-embodied-opensource]
status: complete
updated: 2026-12-28
original:
  - ../../sources/blogs/dexmal_dm05.md
related:
  - ./dexmal-dm1-flash.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../methods/diffusion-policy.md
  - ../methods/pi07-policy.md
  - ../tasks/manipulation.md
  - ../tasks/vision-language-navigation.md
  - ./qwen-vla.md
  - ./qwen-robot-manip.md
  - ./lingbot-vla-v2.md
  - ./dexmal-dw05.md
  - ./robotwin.md
  - ./robocoliseum.md
  - ./robodojo.md
  - ./lerobot.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/dexmal_dm05.md
  - ../../sources/repos/dexmal_opendm.md
  - ../../sources/repos/dexmal_dexbotic.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/opendm.md
  - ../../sources/repos/lerobot.md
summary: "Dexmal DM0.5：Gemma3-4B VLM + 680M Flow-Matching Action Expert 的开放世界 VLA；约 60s 历史、11 类具身 CoT 与 DP 轨迹对齐；官方 **OpenDM** 与 **Dexbotic** 双栈复现，共享 DM05 / LIBERO / RobotWin2 / Table30v2 等权重。"
---

# Dexmal DM0.5（OpenDM · Dexbotic）

**DM0.5**（[技术博客](https://www.dexmal.com/blog/dm0.5)，[OpenDM `dexmal/opendm`](https://github.com/dexmal/opendm)，[Dexbotic `dexmal/dexbotic`](https://github.com/dexmal/dexbotic)，[HF DM05](https://huggingface.co/Dexmal/DM05)）是 [大晓智能（Dexmal）](https://www.dexmal.com/) 在 **DM0**（2026-02）之后的第二代原生具身基础模型，定位从「可控环境复杂动作」走向 **开放世界 zero-shot 与高效 fine-tuning**。架构延续 [VLA](../methods/vla.md) 范式，在 **历史上下文、具身推理、动作监督与数据质量** 上系统增强；官方以 **OpenDM**（DM0.5 专用栈）与 **Dexbotic**（多 VLA 工具箱内的 DM05 一等入口）开源 **同一套 DM05 权重** 与互补训练/推理路径。

## 一句话定义

以 **Gemma3-4B VLM + 680M Action Expert（Flow Matching）** 为骨干，通过 **最长约 60s 的历史视觉上下文**、**11 类具身 CoT 自回归任务** 与 **动态轨迹对齐监督**，在异构机器人数据与导航/人视频混合预训练上构建面向开放指令与长程记忆的 VLA；复现可选 **OpenDM**（`script/dm05_launcher.sh`、JSONL 注册、TRT fast infer）或 **Dexbotic**（`libero_dm05.py`、统一 Inference API、历史帧 `history_images`）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作统一建模的机器人基础策略 |
| VLM | Vision-Language Model | 视觉-语言多模态主干，DM0.5 采用 Gemma3-4B |
| CoT | Chain-of-Thought | 具身推理式自回归辅助任务，强化阶段与意图理解 |
| Flow Matching | Flow Matching | 连续动作生成的流匹配训练目标 |
| DP | Dynamic Programming | 动态规划；用于轨迹进展上的单调动作锚点匹配 |
| SFT | Supervised Fine-Tuning | 监督微调；OpenDM 提供 demo / LIBERO / RobotWin 等入口 |
| OpenDM | OpenDM | Dexmal DM0.5 **专用**训练/推理/HTTP 服务仓库（Apache-2.0） |
| Dexbotic | Dexbotic | Dexmal **VLA 工具箱**；含 DM0/DM05/π0 等（MIT；[arXiv:2510.23511](https://arxiv.org/pdf/2510.23511)） |
| TRT | TensorRT | Fast 推理 backend 的 vision engine 编译路径 |
| VLN | Vision-Language Navigation | 视觉-语言导航；DM0.5-Nav 覆盖 R2R/RxR 类基准 |
| SR | Success Rate | 任务成功率，Table30/LIBERO 等基准常用指标 |

## 为什么重要

- **开放世界叙事 + 可复现栈：** 博文强调未见环境、自然语言与人为干扰下的 **zero-shot**；OpenDM 把同一模型族落到 **可下载权重 + Docker/conda + JSONL SFT + HTTP 推理**，便于选型与二次微调。
- **长程记忆工程化：** **Context Abstraction Layer** 把长达约 **60s** 的关键视觉历史压缩为固定 token 预算，并在「擦桌复位」「人类示范规则」等真机案例上验证短程状态与长程约束两类记忆。
- **监督信号升级：** **Embodiment CoT** 把机器人数据从单一动作标签扩展为任务规划 / 事件预测 / 动作意图联合监督；**Trajectory Alignment** 用 **DP 单调匹配** 缓解遥操作节奏噪声。
- **通才评测覆盖面广：** 同一模型族在 **操作（LIBERO、RoboTwin2.0、Table30 v2、VLA-Arena）** 与 **导航（R2R/RxR）** 均报告领先或 SOTA 数值，便于与 [Qwen-VLA](./qwen-vla.md)、[LingBot-VLA 2.0](./lingbot-vla-v2.md) 对照。

## 核心结构/机制

| 模块 | 作用 |
|------|------|
| **Gemma3 4B VLM** | 多模态主干：理解当前/历史图像、语言指令与场景语义。 |
| **680M Action Expert** | Flow Matching 连续动作头；与 VLM 分组学习率（主干小 LR、专家大 LR）。 |
| **Context Abstraction Layer** | 多历史 slot 时间/空间抽样 → 固定视觉 token；随机历史长度训练，历史缺失时可退化为当前帧策略。 |
| **Embodiment CoT（11 任务）** | 任务阶段/进度、事件与环境预测、未来动作或动作语义摘要等自回归辅助目标。 |
| **Trajectory Alignment Layer** | 对未来动作 chunk 在真实轨迹上做 **单调递增锚点 DP 匹配**，兼顾相邻段轨迹连续性。 |
| **多源混合预训练** | 机器人操作 + 通用 VLM + 导航 + 视频理解；配套异常/静止/低价值动作过滤与跨模态重标注。 |
| **OpenDM 运行时** | `opendm/model/dm05` + `script/dm05_launcher.sh`；default PyTorch 与 TRT **fast** 双 backend；JSONL 数据集注册。 |

## 流程总览（数据 → 训练 → 推理）

```mermaid
flowchart TB
  subgraph data [异构预训练数据]
    R[多本体机器人操作]
    V[通用 VLM / 视频理解]
    N[具身导航轨迹]
    H[第一人称人操作视频]
  end
  subgraph clean [数据清洗]
    F[异常与静止过滤]
    A[跨模态子任务重标注]
  end
  subgraph model [DM0.5]
    VLM[Gemma3 4B VLM]
    HIST[历史上下文抽象]
    COT[11 类具身 CoT]
    ACT[680M Flow-Matching Expert]
    ALIGN[动态轨迹对齐监督]
  end
  subgraph opendm [OpenDM 部署]
    CKPT[DM05 / 下游 checkpoint]
    LAUNCH[dm05_launcher.sh]
    HTTP["/v1/infer HTTP"]
    CHUNK[action chunk + flow steps]
  end
  R --> F
  H --> F
  V --> VLM
  N --> VLM
  F --> VLM
  VLM --> HIST
  HIST --> COT
  COT --> ACT
  ALIGN --> ACT
  ACT --> CKPT --> LAUNCH --> HTTP --> CHUNK
```

## 开源状态

| 项 | 状态（截至 2026-09-29） |
|----|-------------------------|
| **代码（OpenDM）** | **已开源** — [dexmal/opendm](https://github.com/dexmal/opendm)（Apache-2.0） |
| **代码（Dexbotic）** | **已开源** — [dexmal/dexbotic](https://github.com/dexmal/dexbotic)（MIT；DM05 见 [`docs/DM05.md`](https://github.com/dexmal/dexbotic/blob/main/docs/DM05.md)） |
| **基础权重** | **已开源** — [Dexmal/DM05](https://huggingface.co/Dexmal/DM05)（亦见 ModelScope；**两栈共用**） |
| **下游权重** | **已开源** — LIBERO / RobotWin2 / SO101 / VLA-Arena / Table30v2 / **LeRobot** / **RoboDojo-Sim** 等（见下表） |
| **HF 组织** | [Dexmal2026](https://huggingface.co/Dexmal2026) · [Dexmal](https://huggingface.co/Dexmal)（Dexbotic 文档常用） |
| **权重许可** | **Gemma**（HF 模型卡；Gemma3 骨干衍生 checkpoint 须遵守 Gemma 使用条款） |
| **技术报告 PDF** | 博文 + Dexbotic [arXiv:2510.23511](https://arxiv.org/pdf/2510.23511)；benchmark 细节以 OpenDM / Dexbotic docs 为准 |

### OpenDM 与 Dexbotic 怎么选

| 目标 | 优先栈 | 理由 |
|------|--------|------|
| LIBERO 全 SFT / LoRA、与 π0/CogACT **同工具箱**对比 | **Dexbotic** | `libero_dm05.py` / `libero_dm05_lora.py` + FSDP2/DDP recipe |
| 历史帧在线推理（`history_images`） | **Dexbotic** | 2026-09 主线 [History frame inference](https://github.com/dexmal/dexbotic/blob/main/docs/DM05.md#history-frame-inference) |
| RobotWin2、VLA-Arena、Table30v2、SO101、LeRobot、RoboDojo-MEM | **OpenDM** | 专用 playground 与 `docs/en/dm05_*.md` |
| HTTP 服务 + TensorRT **fast** backend | **OpenDM** | `script/dm05_launcher.sh` + `backend=fast` |
| 统一 v1 Inference API（多 VLA 模型） | **Dexbotic** | [`docs/InferenceAPI.md`](https://github.com/dexmal/dexbotic/blob/main/docs/InferenceAPI.md) · `:7891/process_frame` |

### OpenDM 官方动态（README News）

| 日期 | 更新 |
|------|------|
| 2026-08-03 | [`robot_platforms.md`](https://github.com/dexmal/opendm/blob/main/docs/en/robot_platforms.md) — COBOT Magic / DOS-W1 真机相机与 `robot-name` 映射 |
| 2026-07-24 | SO101 pick-cube checkpoint + LoRA SFT 指南 |
| 2026-07-17 | RoboTwin2.0 generalist checkpoint + SFT 栈 |
| 2026-09-23 | XPolicyLab **OpenDM policy**（RoboDojo 转换 + DM05-MEM） |
| 2026-09-14 | [RoboColiseum](./robocoliseum.md) 四榜 **#1** |
| 2026-07-09 | DM0.5 正式发布 + 技术博客 |

### Dexbotic 官方动态（DM05）

| 日期 | 更新 |
|------|------|
| 2026-09-11 | DM05 **历史帧推理**（`history_images` 多帧上下文） |
| 2026-09-10 | DM05 **高性能推理 backend**（文称约 **5×** 核心推理加速） |
| 2026-09-01 | Dexbotic 集成 **DM05** + LIBERO SFT/LoRA 入口 |

### 公开权重分工

| Checkpoint | 用途 | 典型推理配置（OpenDM docs） |
|------------|------|------------------------------|
| [**DM05**](https://huggingface.co/Dexmal/DM05) | 通用预训练底座 / SFT 起点 | 3 图 · chunk **50** · action_dim **14** · `opendm/exp/dm05_exp.py` |
| [**DM05-libero**](https://huggingface.co/Dexmal/DM05-libero) | LIBERO 评测 | 2 图 · chunk **10** · action_dim **7** · `playground/dm05_libero.py` |
| [**DM05-robotwin2**](https://huggingface.co/Dexmal/DM05-robotwin2) | RoboTwin2.0 generalist | 3 图 · chunk **50** · action_dim **14** · `playground/dm05_robotwin2.py` |
| [**DM05-SO101-Pick-Cube**](https://huggingface.co/Dexmal/DM05-SO101-Pick-Cube) | SO101 pick-cube | 见 `docs/*/dm05_so101_lora_training.md` |
| [**DM05-Vla-Arena**](https://huggingface.co/Dexmal/DM05-Vla-Arena) | VLA-Arena | 见 `docs/*/dm05_vla_arena.md` |
| [**DM05-Table30v2**](https://huggingface.co/collections/Dexmal/dm05-table30v2) | RoboChallenge Table30 v2 集合 | 见 `docs/*/dm05_robochallenge.md` |
| [**DM05-Lerobot**](https://huggingface.co/Dexmal/DM05-Lerobot) | **LeRobot 格式** 基座（`lerobot-train` SFT 入口） | `library_name: lerobot`；非任务专用 checkpoint |
| [**DM05-MEM-Robodojo-Sim**](https://huggingface.co/Dexmal/DM05-MEM-Robodojo-Sim) | [RoboDojo](./robodojo.md) 仿真 generalist（**20 帧 head 历史**） | ARX X5 双臂；chunk 50 / 执行前 25 步 |

## 源码运行时序图

节点对齐 [`sources/repos/dexmal_opendm.md`](../../sources/repos/dexmal_opendm.md) 与 OpenDM README / `docs/en/dm05_inference.md`。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 / 控制器
    participant HF as Hugging Face / ModelScope
    participant ENV as Docker dexmal/opendm 或 conda
    participant LAUNCH as script/dm05_launcher.sh
    participant EXP as opendm/exp 或 playground/*
    participant TRAIN as opendm/trainer
    participant INFER as opendm/infer
    participant HTTP as HTTP /v1/infer
    U->>HF: 下载 DM05 或下游 checkpoint
    U->>ENV: pip install -e .（可选 .[fast-infer]）
    alt SFT / 评测训练
        U->>LAUNCH: --task train --exp playground/dm05_*.py
        LAUNCH->>EXP: 加载注册数据集 JSONL
        EXP->>TRAIN: 计算/复用 norm_stats → 保存 checkpoint
        TRAIN-->>U: user_checkpoints/... + norm_stats.json
    else 推理服务
        U->>LAUNCH: --task inference --model-name-or-path ckpt
        LAUNCH->>INFER: default 或 backend=fast（TRT+Triton）
        INFER->>HTTP: 监听端口（如 7891）
        U->>HTTP: 多相机图 + state + prompt + robot_type
        HTTP-->>U: action chunk（反归一化）
    end
```

- **最短复现（OpenDM）：** Docker `dexmal/opendm:latest` → `hf download Dexmal/DM05` → `script/dm05_launcher.sh --task inference --exp opendm/exp/dm05_exp.py …`。
- **下游对齐：** 勿混用「A 基准 checkpoint + B 基准 playground / chunk / 图像键」；`norm_stats` 与 `robot_type` 必须同训。

### Dexbotic 运行时序图（LIBERO · DM05）

节点对齐 [`sources/repos/dexmal_dexbotic.md`](../../sources/repos/dexmal_dexbotic.md) 与 [`docs/DM05.md`](https://github.com/dexmal/dexbotic/blob/main/docs/DM05.md)。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 / 评测客户端
    participant HF as Hugging Face
    participant ENV as Docker dexmal/dexbotic:dm05
    participant PG as libero_dm05.py
    participant SRV as HTTP :7891/process_frame
    U->>HF: 下载 DM05 或 DM05-libero + norm_stats
    U->>ENV: pip install -e .
    alt LIBERO 全 SFT / LoRA
        U->>PG: torchrun --task train（FSDP2 或 DDP LoRA）
        PG-->>U: user_checkpoints/dexbotic/libero_dm05/...
    else 推理 / dexbotic-benchmark
        U->>PG: --task inference --model_name_or_path ckpt
        PG->>SRV: 加载 checkpoint + norm_stats
        U->>SRV: text + agentview/wrist（可选 history_images）
        SRV-->>U: action chunk
    end
```

- **LIBERO 官方 99.0% 行：** serve [Dexmal/DM05-libero](https://huggingface.co/Dexmal/DM05-libero)，勿误用未微调 Base 做评测。

## LeRobot 源码运行时序图

LeRobot 固定提交 `9e5ee98` 把 DM0.5 集成为 `policy.type=dm05`（`src/lerobot/policies/dm05/`，文档 `docs/source/dm05.mdx`，检查点 `lerobot/dm05_base`、`lerobot/dm05_libero`）。该适配器包住 OpenDM 的核心模型（`core/modeling.py` 的 `DM05CoreVLAModel`，Gemma3 VLM + `DM05ActionExpert`），保留 OpenDM 的模型路径但改用标准 LeRobot 数据集、处理器、训练与评测。

```mermaid
sequenceDiagram
    autonumber
    participant Tr as lerobot_train.train / lerobot_eval.rollout
    participant Fa as policies.factory.make_policy / make_pre_post_processors
    participant Pre as make_dm05_pre_post_processors
    participant Pol as DM05Policy (modeling_dm05.py)
    participant Core as DM05CoreVLAModel (core/modeling.py)

    Tr->>Fa: --policy.path=lerobot/dm05_base
    Fa->>Pol: DM05Policy.__init__ / from_pretrained（LeRobot 检查点含 core_config；原始 Dexmal/DM05 则一次性转换）
    Fa->>Pre: Rename → AddBatchDim → Normalizer → DM05ClipNormalizedProcessorStep → DM05StateBinsProcessorStep → DM05TokenizerProcessorStep(Gemma3 processor，渲染相机+任务+状态 bin)
    Pre-->>Tr: input_ids / pixel_values / attention_mask / states / actions
    Tr->>Pol: policy(batch) = forward → _prepare_model_inputs(include_actions=True)
    Pol->>Core: forward：VLM 前缀 → build_action_adarms_cond（时间 MLP）→ _suffix_forward（动作专家，合并注意力）
    Core-->>Pol: masked_flow_matching_loss（按 action_dim_mask / action_is_pad 掩码）
    Pol-->>Tr: loss = fm_loss（核心 forward 文档字符串：LeRobot 集成只用 flow-matching 损失）
    Tr->>Pol: 推理 select_action；队列空时 predict_action_chunk
    Pol->>Core: inference_action：compute_dm05_prefix_cache 一次 → diffusion_steps(默认 10) 次 Euler 去噪（可选 compiled suffix）
    Core-->>Pol: (B, chunk_size, 32) 动作
    Pol-->>Tr: 裁到数据集动作维度 → unnormalize → AbsoluteActionsProcessorStep（若用相对动作）
```

## LeRobot 实现

- **范围（读源码所见）：** `DM05Policy.forward` 返回核心模型的 `outputs.loss`；核心 `forward` 的文档字符串写明「LeRobot integration only uses flow-matching loss」，返回值 `DM05OutputWithPast` 的 `loss` 即 `fm_loss`（另有 `ar_loss` 字段）。因此上文博客里的 **11 类具身 CoT 自回归监督、约 60s 历史上下文抽象、动态轨迹对齐** 均不在 LeRobot 训练路径内（历史帧推理见 Dexbotic；OpenDM 的 `DM05-MEM` 检查点同理）——这是对本页「核心结构/机制」表的重要限定。
- **默认值（`configuration_dm05.py`）：** `chunk_size=50`、`n_action_steps` 默认等于 `chunk_size`、`max_action_dim=32`（核心模型上限）、`diffusion_steps=10`、`add_state=True`；基础检查点记录 OpenDM 的 14 维状态/动作契约，微调时从目标数据集解析维度。
- **LIBERO 复现（文档）：** `lerobot/dm05_libero` 训练 50000 步，40 个任务各 5 局共 200 局：197/200（98.5%，Spatial 49/50、Object 50/50、Goal 50/50、LIBERO-10 48/50）；文档明说这不是 2000 局的标准协议，与上表 OpenDM 的 99.0% 不是同一次评测。
- **安装与检查点：** `pip install -e ".[training,dm05]"`；须使用完整的检查点目录（策略权重+配置+处理器状态），单独的 `model.safetensors` 不够。许可：集成代码 Apache-2.0，权重随各自模型卡（Gemma）。
- **论文：** 未找到 DM0.5 的 arXiv 论文，一手资料为官方技术博客；前代 DM0 另有论文 arXiv:2602.14974（*DM0: An Embodied-Native Vision-Language-Action Model towards Physical AI*，arXiv API 核对标题）。本页标注的 DM0.5 细节均来自博客/仓库归档，本次未独立复核博客原文。

## 工程实践

| 项 | 要点 |
|----|------|
| **环境（OpenDM）** | Docker `dexmal/opendm:latest`；Python 3.10 + flash-attn |
| **环境（Dexbotic）** | Docker `dexmal/dexbotic:dm05` 或通用 `dexmal/dexbotic`；[`docs/DM05.md`](https://github.com/dexmal/dexbotic/blob/main/docs/DM05.md) |
| **GPU** | 训练建议 **8 卡**（Dexbotic LoRA 可 8×4090）；推理 **1 卡** |
| **推理频率（博客）** | 默认 50-step chunk + 10 flow steps；**4090 ~10Hz**、**H100 ~20Hz** |
| **Fast backend** | 需 TensorRT、Triton、`torch.nn.attention.flex_attention`；首次启动有 ONNX/TRT 构建开销 |
| **数据** | JSONL episode；注册于 `opendm/dataset/*.py`；demo 烟测用 `assets/demo/` |
| **机型映射** | 真机改动与算法侧 robot-name 见 `docs/*/robot_platforms.md`（COBOT Magic / DOS-W1 等） |
| **MaaS** | 在线试用入口 <https://maas.dexmal.com/>（不等同于本地复现） |

## 公开结果（博客 + OpenDM README，以官方更新为准）

| 场景 | 亮点 |
|------|------|
| **Zero-Shot** | 8 类动作原语 × 7 类语义约束；Dexmal-Mirror 上 **DM0.5 > DM0**，Franka 上 **DM0.5-Droid > π0.5-Droid** |
| **Table30 v2 Generalist** | **43% SR**，Score **54.42**（README 对照 Pi0.5：31.48 / 14.3%） |
| **LIBERO** | 平均 **99.0%** |
| **RoboTwin2.0** | Clean **93.6%** / Rand **93.3%**（平均约 **93.5%**） |
| **VLA-Arena** | L0 **89.0%** / L1 **53.6%** / L2 **44.1%** |
| **R2R / RxR**（DM0.5-Nav） | R2R Val-Unseen **SR 59.7%**、**NE 4.8**；RxR 四项指标文称第一 |
| **[RoboColiseum](./robocoliseum.md)**（2026-09-15 API） | 四榜均 **#1**：instruction **0.844** / spatial **0.615** / manip **0.637** / robust **0.734** |
| **鲁棒性** | 九组第三视角相机扰动成功率 **80–100%**；人为移动目标/遮挡后仍能重规划 |

## 与相近路线的关系

- **相对 DM0：** 同一机构代际升级，重点在 **开放 zero-shot、历史记忆、CoT 监督与轨迹对齐**。
- **相对 [π₀.₇](../methods/pi07-policy.md) / OpenPI 系：** 同属 **VLM + flow/chunk 动作** 族；DM0.5 更突出 **长历史 token 抽象** 与 **具身 CoT**；OpenDM README 在 LIBERO / RobotWin / Table30 上直接对照 **Pi0 / Pi0.5**。
- **相对 [Qwen-VLA](./qwen-vla.md) / [LingBot-VLA 2.0](./lingbot-vla-v2.md)：** 均为开源或半开源通才 VLA；DM0.5 以 **OpenDM 全栈 + Gemma 骨干 + 60s 记忆叙事** 区分。
- **相对 [Dexmal DW05](./dexmal-dw05.md)：** 同机构双线——DM0.5 偏 **开放世界 VLA（语言→动作）**；DW05 偏 **Wan + MoT 世界–动作联合**；DW05 加载示例在 **Dexbotic** `dexbotic.model.dw05`。
- **OpenDM vs Dexbotic：** 共享 **DM05** 权重；OpenDM 覆盖 **更广 sim benchmark + fast HTTP**；Dexbotic 覆盖 **多 VLA 共栈 + LIBERO recipe + 历史帧 API**（见 [`dexmal_dexbotic.md`](../../sources/repos/dexmal_dexbotic.md)）。

## 常见误区或局限

- **误区：高 LIBERO 分即等于开放世界已解决。** 仿真微调榜与 **zero-shot 真机开放指令** 衡量不同能力；应同时看 Table30、VLA-Arena、相机扰动与人为干扰案例。
- **误区：历史记忆只靠加长上下文窗口。** DM0.5 依赖 **历史抽样抽象 + CoT 阶段监督 + 下游 SFT 激活** 的组合。
- **误区：任意 checkpoint 可套任意 playground。** OpenDM 明确要求入口、chunk、图像键、action_dim 与 **norm_stats / robot_type** 同源。
- **局限：** Fast 推理对 TRT/Triton/FlexAttention 依赖硬；导航侧 **DM0.5-Nav** 指标主要来自博文，OpenDM 当前公开 docs 更侧重操作 benchmark 与真机 SFT。
- **部署：** 推理 **10–20Hz** 仍常需 [Action Chunking](../methods/action-chunking.md) 与低层控制器配合。

## 参考来源

- [lerobot.md](../../sources/repos/lerobot.md)：LeRobot 固定提交 9e5ee98 的 `docs/source/dm05.mdx` 与 `src/lerobot/policies/dm05/`
- [OpenDM 仓库归档](../../sources/repos/dexmal_opendm.md)
- [Dexbotic 仓库归档](../../sources/repos/dexmal_dexbotic.md)
- [DM0.5 官方博客归档](../../sources/blogs/dexmal_dm05.md)
- [OpenDM GitHub](https://github.com/dexmal/opendm)
- [DM0.5 技术博客](https://www.dexmal.com/blog/dm0.5)
- [DM05 Hugging Face 模型页](https://huggingface.co/Dexmal/DM05)
- [DM05 Hugging Face collection](https://huggingface.co/collections/Dexmal/dm05)
- [OpenDM 源码归档](../../sources/repos/opendm.md)（<https://github.com/dexmal/opendm>）
- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 关联页面

- [DM1-Flash](dexmal-dm1-flash.md)：后续 5B 模型，共用 OpenDM 仓库入口但权重、API 与训练实现不同；不要将 DM0.5 训练代码当作 DM1。

- [VLA（Vision-Language-Action）](../methods/vla.md) — 方法总览与 DM0.5 在 flow/chunk 族中的位置
- [Action Chunking](../methods/action-chunking.md) — 50 步 chunk 与 10Hz 推理的部署语境
- [Manipulation](../tasks/manipulation.md) — Table30、LIBERO、RoboTwin 等操作评测语境
- [Vision-Language Navigation](../tasks/vision-language-navigation.md) — DM0.5-Nav 与 R2R/RxR
- [RoboTwin 2.0](./robotwin.md) — `DM05-robotwin2` 与数据注册对齐
- [RoboColiseum](./robocoliseum.md) — Genie Sim 四榜仿真挑战赛（DM0.5 四榜领先）
- [LeRobot](./lerobot.md) — `DM05-Lerobot` 与 `lerobot-train` 微调入口
- [Qwen-VLA](./qwen-vla.md) — 操作+导航通才对照
- [π₀.₇ Policy](../methods/pi07-policy.md) — zero-shot 对比基准 π0.5-Droid 所属路线
- [Dexmal DW05](./dexmal-dw05.md) — 同机构 Wan+MoT 世界–动作联合开源线
- [国内具身开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) — 本页为该清单对应条目的 canonical 详情节点
- [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) — 同公司其它开源入口

## 推荐继续阅读

- [OpenDM README](https://github.com/dexmal/opendm)
- [Dexbotic README · DM05 教程](https://github.com/dexmal/dexbotic/blob/main/docs/DM05.md)
- [Dexbotic 在线文档](https://dexbotic.com/docs/)
- [DM0.5 官方博客（Dexmal）](https://www.dexmal.com/blog/dm0.5)
- [DM05 Inference Guide](https://github.com/dexmal/opendm/blob/main/docs/en/dm05_inference.md)
- [VLA 开源复现景观（2025）](../overview/vla-open-source-repro-landscape-2025.md)
