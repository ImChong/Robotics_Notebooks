---
type: method
tags: [human-motion, text-to-motion, flow-matching, diffusion-transformer, smpl-h, preference-optimization, digital-human]
status: complete
updated: 2026-12-07
related:
  - ./diffusion-motion-generation.md
  - ./dart-control.md
  - ./genmo.md
  - ../entities/awesome-text-to-motion-zilize.md
  - ../entities/gen2humanoid.md
  - ../entities/paper-molingo.md
  - ../entities/paper-gentrack.md
  - ../formalizations/probability-flow.md
  - ../entities/paper-hy-motion-1-0.md
sources:
  - ../../sources/papers/hy_motion_arxiv_2512_23464.md
  - ../../sources/repos/tencent_hunyuan_hy_motion_1_0.md
  - ../../sources/papers/gentrack_arxiv_2608_01410.md
  - ../../sources/repos/gen2humanoid.md
original:
  - ../../sources/papers/hy_motion_arxiv_2512_23464.md
  - ../../sources/repos/tencent_hunyuan_hy_motion_1_0.md
summary: "腾讯混元 HY-Motion 1.0：将 DiT+流匹配的人体文本→3D 运动生成扩至十亿级参数，配套三千小时级预训练、四百小时级高质量微调与 DPO/Flow-GRPO 对齐，并开源代码与权重。"
---

# HY-Motion 1.0（文本→3D 人体运动的规模化流匹配 DiT）

**HY-Motion 1.0**（Tencent Hunyuan 3D Digital Human Team，arXiv:2512.23464）面向 **文本描述 + 期望时长** 生成 **SMPL-H** 骨架上的 **3D 人体运动片段**。论文主张的差异化点在于：在 **人体 T2M** 领域首次把 **DiT + 流匹配** 推到 **>1B 参数**，并用 **「大规模预训练 → 高质量微调 →（DPO + Flow-GRPO）」** 的全阶段训练把 **指令跟随** 与 **运动质量** 同时拉高；配套数据管线把 **野外视频（GVHMR→SMPL-X）**、**动捕** 与 **3D 美术动作** 统一到同一表示与清洗规范。

## 一句话定义

**十亿级 DiT 流匹配生成器 + 独立时长/改写 LLM + 人类偏好与 Flow-GRPO 细化**，在统一 SMPL-H 数据与多级动作分类上实现开源 SOTA 级文本驱动人体运动合成。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DiT | Diffusion Transformer | 以 Transformer 为骨干的扩散生成架构 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| SOTA | State of the Art | 当前最优水平 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| SFT | Supervised Fine-Tuning | 用监督数据将通用模型适配到特定任务分布 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- **Scaling 证据**：把 **流匹配 + Transformer 扩散骨干** 在人体运动域做到 **B 级参数**，为「T2M 是否吃 scaling law」提供了正面样本（SSAE 指令对齐率达 **78.6%**，显著高于 MoMask `58.0%` 与 Go to Zero `52.7%`；人工评分指令遵循 `3.24`、运动质量 `3.43`），可与机器人侧 [Diffusion-based Motion Generation](./diffusion-motion-generation.md)、VLA 动作头等路线对照。
- **数据工程可复用**：从 **1,200 万视频候选** 经 GVHMR 重建、SMPL-H 重定向与物理伪影过滤得到 **>3000h** 预训练数据及 **~400h** 精修子集，与 **Sim2Real / 动捕资产入库** 的管线思维相通。
- **对齐栈完整**：在监督之外显式引入 **DPO（4 万对筛 9,228 高信息人类偏好对）** 与 **Flow-GRPO（TMR 语义奖励 + 物理平滑/足滑/越界惩罚）**，对应「似然最优 ≠ 观感最优」的常见生成模型痛点。
- **与机器人链路的接口**：输出为 **201D SMPL-H 时间序列**，便于经 [GMR](./motion-retargeting-gmr.md) 等管线映射到人形/游戏引擎执行器（仍需单独处理接触、平衡与执行器动力学）。[GenTrack](../entities/paper-gentrack.md) 把同类流匹配骨干换成 **38D G1 头** 后，用 SONIC/ProtoMotions 闭环执行做 FlowGRPO 物理对齐（附录标 $G_0$ 为 HYMotion）。

## 主要技术路线

1. **数据优先的 scaling**：海量视频 → 单人多段候选 → **GVHMR** 三维重建 → **SMPL-H 统一 + 强过滤** → VLM/人工/LLM 文本闭环，支撑 **>3000h** 预训练与 **~400h** 精修微调（与 [Contact Dynamics](../concepts/contact-dynamics.md) 所强调的足端物理不同，本工作优先覆盖与文本对齐的 **运动语义**）。
2. **生成骨干**：**DiT 双流–单流混合** + **流匹配速度场**（数学背景见 [Probability Flow](../formalizations/probability-flow.md)）+ **非对称跨模态注意力** 与 **窄带时序窗**，把 **Qwen3** 词级条件与 **CLIP** 全局条件分层注入。
3. **对齐与产品化接口**：**DPO** 吸收人类成对判断 → **Flow-GRPO** 用可微/可评分的显式目标继续细化；另训 **时长预测 + 提示改写 LLM** 把随意用户语言映射到训练域内的结构化指令与 clip 长度。

## 核心结构

### 1. 数据与标注

| 阶段 | 内容 |
|------|------|
| 采集 | 野外高质量视频（与 HunyuanVideo 管线衔接）、~500h 动捕与 3D 资产 |
| 重建 | 视频侧用 **GVHMR** 估计 **SMPL-X** 轨迹 |
| 统一 | 全量 **重定向到 SMPL-H（22 关节体，无手部）**；去重、姿态/速度/位移异常、静态段、脚滑等过滤 |
| 规范 | **30 fps**；**≤12s** 切段；canonical 坐标（Y-up、起点原点、初始朝 +Z） |
| 文本 | **VLM** 生成初稿 + 关键词；高质量子集 **人工纠错**；**LLM** 结构化与 **多措辞增广** |
| 分类 | 六级 **>200** 叶类别，顶层 6 大类（Locomotion / Sports / Fitness / Daily / Social-Leisure / Game character） |

### 2. 运动表示（每帧 201 维）

根平移、全局朝向（**6D 旋转**）、**21** 个关节局部旋转（各 6D）、**22** 个关节局部位置；与 **DART** 等动画友好表示更接近，**刻意不采用 HumanML3D 主流 263 维格式**，且 **不显式建模足接触 / 速度通道** 以换训练收敛。

### 3. HY-Motion DiT 主干

- **双流 → 单流**：先独立处理运动 latent 与文本 token，经 **联合注意力** 交互，再在单流中 **拼接** 后做深层融合（含并行 **空间/通道注意力** 设计）。
- **文本条件分层**：**Qwen3-8B** 提供 **token 级**语义；经 **Bidirectional Token Refiner** 缓解因果 LLM 特征对非自回归扩散的上下文不足；**CLIP-L** 提供 **全局**向量，与 **时间步嵌入** 一并通过 **AdaLN** 注入。
- **归纳偏置**：**非对称跨模态 mask**（运动可看全文文本，文本不看运动，避免噪声回灌）；运动支 **121 帧窄带**时序注意力（30 fps 下强调局部动力学）；**RoPE** 施加在 **文本+运动拼接序列** 上统一相对位置编码。
- **生成目标**：**流匹配** + **最优传输线性桥**（常数目标速度场），推理为 **ODE** 数值积分（如 Euler）。

### 4. 时长预测与提示改写

独立 **Qwen3-30B-A3B**：**SFT** 在「合成随意用户 prompt → 优化 prompt + 时长」三元组上监督；**GRPO** 阶段用更强模型作 **裁判** 强化 **语义忠实** 与 **时长物理可信**。

### 5. 训练阶段

1. **预训练**：全量 **>3000h** $\mathcal{D}_{\text{all}}$，标准流匹配损失，建立宽覆盖运动先验（允许噪声带来的高频抖动、脚滑等残留）。
2. **高质量微调**：**~400h** $\mathcal{D}_{\text{HQ}}$，学习率 **0.1×** 预训练，压artifact 并强化细粒度指令（如左右手区分）。
3. **RL 对齐**：先用 **DPO** 内化 **人类成对偏好**（从约 4 万对中筛 **9228** 高信息对）；再用 **Flow-GRPO** 优化 **显式物理/语义奖励**（流匹配模型上的 **组内相对优势** 归一化变体）。

## 流程总览（Mermaid）

```mermaid
flowchart TB
  subgraph data["数据管线"]
    V["野外视频\n(HunyuanVideo 候选)"]
    M["动捕 / 3D 资产"]
    GVH["GVHMR → SMPL-X"]
    RT["重定向 + 过滤\n→ 统一 SMPL-H"]
    CAP["VLM caption\n+ 人工 + LLM 增广"]
    V --> GVH
    GVH --> RT
    M --> RT
    RT --> CAP
  end

  subgraph llm_side["时长 / 改写 LLM"]
    U["用户 prompt"]
    SFT["SFT：优化 prompt + 时长"]
    GRPO["GRPO：裁判模型偏好"]
    U --> SFT --> GRPO
  end

  subgraph dit["HY-Motion DiT + Flow Matching"]
    TENC["Qwen3-8B + Refiner\n+ CLIP 全局 AdaLN"]
    DIT["双流→单流 DiT\n非对称 mask + 窄带时序"]
    FM["流匹配速度场\nODE 采样"]
    TENC --> DIT
    DIT --> FM
  end

  CAP --> DIT
  GRPO -->|"结构化 prompt\n+ 期望时长"| DIT
  FM --> OUT["SMPL-H 运动序列"]
```

## 源码运行时序图

官方推理入口命令：`python3 local_infer.py --model_path ckpts/tencent/HY-Motion-1.0`（可加 `--device_ids 0,1 --input_text_dir examples/example_prompts/`）。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as local_infer.py main
  participant RT as T2MRuntime
  participant PR as PromptRewriter
  participant PL as MotionFlowMatching
  participant TE as HYTextModel
  participant DiT as motion_transformer
  participant OUT as save_visualization_data 与 SMPLH2WoodFBX

  CLI->>RT: 读取 config.yml 与 latest.ckpt 并构造 T2MRuntime
  RT->>PL: load_object 构建 pipeline 并 load_in_demo 载入权重与文本编码器
  CLI->>CLI: process_input_file 解析 json 或 txt 为任务列表并用线程池并发
  loop 每条 prompt
    opt 未同时关闭改写与时长估计
      CLI->>RT: rewrite_text_and_infer_time
      RT->>PR: rewrite_prompt_and_infer_time 返回时长与 short_caption
    end
    CLI->>RT: generate_motion 传入文本 种子列表 时长 cfg_scale
    RT->>PL: generate 并在 _acquire_pipeline 占用的 GPU 上执行
    PL->>TE: encode_text 得到句向量与 LLM 上下文特征
    PL->>DiT: torchdiffeq.odeint 积分速度场 每步带 CFG 无条件与条件两路
    DiT-->>PL: 末态隐变量 经反归一化与 _decode_o6dp 解码为 SMPL-H 运动
    RT->>OUT: save_visualization_data 落盘 npz 与元信息
    OUT-->>CLI: 装有 FBX SDK 时 convert_npz_to_fbx 导出 fbx 与 txt
  end
  CLI->>CLI: save_batch_results 写出汇总结果
```

图依据：`Tencent-Hunyuan/HY-Motion-1.0@c71ea6c`（2026-12-07 核对），通读了 `README.md` 运行步骤、`local_infer.py`、`hymotion/utils/t2m_runtime.py`、`hymotion/pipeline/motion_diffusion.py` 的 `load_in_demo` / `encode_text` / `generate`，以及 `hymotion/prompt_engineering/prompt_rewrite.py` 的 `rewrite_prompt_and_infer_time`。未下载权重、未实际运行。

## 工程实践

- **模型配置与显存门槛**：官方开源仓库（[Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)）提供全尺寸 **HY-Motion-1.0 (1.0B)** 与轻量版 **HY-Motion-1.0-Lite (0.46B)**，最低分别需要约 **26 GB** 与 **24 GB VRAM**（单 seed、prompt ≤ 30 词、时长 < 5s）；若 VRAM 紧张可在启动 `gradio_app.py` 或 `local_infer.py` 时关闭 LLM 提示改写（`DISABLE_PROMPT_ENGINEERING=True` 或 `--disable_rewrite`）。
- **推理调用链（实测源码）**：CLI 入口 `local_infer.py` 构建 `T2MRuntime` 后，先可选调用 `rewrite_text_and_infer_time`（基于 `PromptRewriter`）估算时长与润色描述，再由 `generate_motion -> pipeline.generate` 积分 DiT 流速度场生成 SMPL-H 参数，最后按需经过 `SMPLH2WoodFBX` 导出 `.fbx` 或输出字典/HTML 预览。
- **生态扩展**：官方于 2026-10 补充发布了基于 HY-Motion-1.0 构建的 Video2Motion 扩展 `FlowHMR`，以及结构化语义对齐评测脚本（`ssae/` 目录）。

## 局限与风险

- **≠ 可直接驱动实机足式控制**：论文语境是 **数字人 / 动画级** 生成；落地机器人需 **物理约束、接触规划与低层跟踪**，参见 [Diffusion-based Motion Generation](./diffusion-motion-generation.md) 中的分布偏移讨论。
- **表示与 HumanML3D 不兼容**：采用 201 维 SMPL-H（含根平移、6D 全局旋转、21 关节局部 6D 旋转及 22 关节位置，刻意舍弃速度与足接触标签）；若要对齐经典 263D 基准，需 **显式转换** 或重新训练评估头。
- **商用与显存限制**：代码及权重含专属许可约束（见仓库根目录 `License.txt`）；完整训练三阶段数据与 `Qwen3-30B-A3B` 改写模型需要远超单张消费卡的计算预算。

## 关联页面

- [Diffusion-based Motion Generation](./diffusion-motion-generation.md) — 机器人侧扩散/流式轨迹生成的对照入口
- [DART（DartControl）](./dart-control.md) — 自回归原语潜扩散 + 在线文本/空间控制；运动表示选择相近
- [MoLingo](../entities/paper-molingo.md) — HumanML3D 协议上的语义对齐连续 latent + AR flow（CVPR 2026）
- [GENMO（统一人体运动估计与生成）](./genmo.md) — 另一套「人体扩散大模型」多模态条件设计对照
- [Awesome Text-to-Motion（Zilize）](../entities/awesome-text-to-motion-zilize.md) — T2M 文献与数据集拓扑索引
- [Probability Flow](../formalizations/probability-flow.md) — 流匹配与连续归一化流基础
- [GMR: 通用动作重定向](./motion-retargeting-gmr.md) — 从人体 SMPL 系运动到机器人骨架的常见工程落点
- [Gen2Humanoid](../entities/gen2humanoid.md) — HY-Motion + GMR 的端到端文本→人形参考管线集成
- [HY-Motion vs GENMO vs Kimodo](../comparisons/hy-motion-vs-genmo-vs-kimodo.md) — 三条「文本/多模态 → 人体运动」生成式骨干选型对比
- [GenTrack（论文实体）](../entities/paper-gentrack.md) — HYMotion 风格 \(G_0\) 接到 G1 执行环的后训练（AAAI 2027，未开源）

## 参考来源

- [sources/papers/hy_motion_arxiv_2512_23464.md](../../sources/papers/hy_motion_arxiv_2512_23464.md)
- [sources/repos/tencent_hunyuan_hy_motion_1_0.md](../../sources/repos/tencent_hunyuan_hy_motion_1_0.md)

## 推荐继续阅读

- [HY-Motion 1.0 论文（arXiv:2512.23464）](https://arxiv.org/abs/2512.23464)
- [GitHub：Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)
- [Hugging Face：tencent/HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0)
