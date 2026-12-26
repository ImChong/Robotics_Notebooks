---
type: entity
tags: [world-models, video-generation, multimodal, open-source, audio-video, comfyui, synthetic-data]
status: complete
updated: 2026-11-23
project: https://www.minimax.io/blog/minimax-h3
code: https://github.com/MiniMax-AI/MiniMax-H3
original:
  - ../../sources/sites/minimax-h3-blog.md
  - ../../sources/repos/minimax-h3.md
related:
  - ./mora-world.md
  - ./comfyui.md
  - ./paper-harnesseval-w.md
  - ../concepts/video-as-simulation.md
  - ../concepts/world-action-models.md
  - ../methods/generative-data-augmentation.md
  - ../methods/generative-world-models.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ./cosmos-3.md
  - ./paper-wan-video.md
  - ./minimax-h3-orb360-cardspin.md
  - ./minimax-h3-360-orbit-lora.md
  - ./minimax-h3-image.md
  - ./paper-spark-h3.md
sources:
  - ../../sources/sites/minimax-h3-blog.md
  - ../../sources/repos/minimax-h3.md
  - ../../sources/repos/comfyui-rh-minimax-h3.md
  - ../../sources/sites/runninghub-rh-enhanced-h3-camp.md
  - ../../sources/repos/matlowai-minimax-h3-orb360-cardspin.md
  - ../../sources/repos/pablodawson-minimax-h3-360-orbit-lora.md
summary: "MiniMax H3 是通用全模态音视频生成系统：统一 T2VA/FL2VA/Ref2VA，原生 32 kHz 立体声，768p Base + In-Context 2K；开源 H3-Base 与权重（Community License），Context-IR 与部分 2K/稀疏注意力模块未随仓发布；HarnessEval-W Prompt I2V Overall 74.3；RunningHub RH Enhanced Camp 与 ComfyUI 插件提供云端/本地工程入口。"
---

# MiniMax H3

**MiniMax H3**（[官方博客](https://www.minimax.io/blog/minimax-h3)，[GitHub](https://github.com/MiniMax-AI/MiniMax-H3)，[Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3)）是 MiniMax 的 **任务泛化型全模态生成系统**：在 **文本、图像、视频、音频** 组成的上下文中统一理解与生成，输出 **4–15 s、24 FPS、32 kHz 立体声** 的联合音视频（短边默认 **768p**，**2K** 经 Regenerate / In-Context 路径）。在机器人知识库中，它主要作为 **世界模型 / 仿真视频 / 合成数据** 栈的高性能 **Prompt I2V** 候选，而非控制策略训练环。

## 一句话定义

**用一套 H3-Omni Transformer 同时 denoise 视频与音频 latent，把「T2V、I2V、参考编辑、配音」从分立专家收成自然语言驱动的全模态生成——开源侧以 H3-Base 768p 为主，高质量 2K 与 Context-IR 仍依赖官方 API 或未发布模块。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| H3 | MiniMax H3 系列 | 第三代 Hailuo 全模态生成系统 |
| T2VA | Text to Video and Audio | 纯文本生成联合音视频 |
| FL2VA | First/Last frame to Video and Audio | 首帧/尾帧/首尾帧驱动（含 I2V） |
| Ref2VA | Reference to Video and Audio | 有序多模态参考（图/视/音） |
| V2A | Video to Audio | 固定画面重生成音频（配音/改声） |
| VAE | Variational Autoencoder | H3-VisualVAE + H3-AudioVAE 编解码 latent |
| IR | Intermediate Representation | **H3-Context-IR**：复杂指令预处理（**未开源**） |

## 核心信息

| 字段 | 内容 |
|------|------|
| **发布** | 博客 2026-07-31；权重与代码已公开 |
| **许可** | MiniMax H3 **Community License**（非 Apache；商用/再分发须读 `LICENSE`） |
| **开源** | **部分开源** — H3-Base 推理 + HF 权重 + Diffusers；**Context-IR、稀疏注意力、Regenerate-2K 模块** 文档标注 **未发布或 API-only** |
| **骨干** | Qwen3-VL-32B（H3-Encoder 第 50 层 hidden → Omni Transformer）；联合预测音视频 latent |
| **评测** | [HarnessEval-W](./paper-harnesseval-w.md) Prompt I2V Overall **74.3**（#4，低于 Seedance 2.0 / Wan 2.7 / Kling 3.0 等闭源） |
| **工程** | [RunningHub RH Enhanced Camp](../../sources/sites/runninghub-rh-enhanced-h3-camp.md)（workflowId `2103108085243867138`）；[ComfyUI-RH 插件](../../sources/repos/comfyui-rh-minimax-h3.md) |

## 为什么重要

- **音视频同扩散：** 非「先无声视频再贴 BGM」——利于 **口型、环境声、动作声** 一致，适合广告/叙事短片；对机器人 **sim 视频 / 演示合成** 是高质量素材源（仍须 Sim2Real 判别）。
- **任务泛化：** Ref2VA 支持多图/多 clip 参考（如运镜 + 人物 + 音频），与 **V2V 动作迁移、品牌字渲染** 等同栈，减少为每个子任务维护独立模型。
- **开源可本地：** 官方仓 + HF 权重 + RunningHub **INT8 ConvRot** 包，可在 **24GB** 级 GPU 上通过 Comfy 节点跑 T2VA/FL2VA/Ref2VA（见插件 README）。
- **开放边界要读清：** 官方 2K 与复杂 prompt **强依赖 Context-IR**；仅克隆 GitHub **不等于** 复现官网 2K 成片。

## 核心原理

按 [MiniMax-H3 官方原始模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的模块定义，H3-Base 将文本、图像、视频和音频按模态编码并打包为统一序列，使用多模态三维 RoPE（时间、高度、宽度）标识位置，再由单流 **H3-Omni Transformer** 联合预测视频与音频 latent。主要模块及计算边界为：

| 组件 | 官方结构与作用 |
|---|---|
| H3-Encoder | 复用 Qwen3-VL-32B 完整预训练参数，取第 50 层隐藏状态；模型所需特殊 tokenizer 与配置随 H3 权重提供 |
| H3-VisualVAE | 时序因果视觉 VAE，空间压缩 16 倍、时间压缩 4 倍、24 latent channels（f16t4d24）；进一步采用 `1×2×2` patch |
| H3-AudioVAE | 左右声道共享编解码器但独立处理；每声道将 32kHz 音频编码为 40Hz 的 latent token |
| H3-Omni Transformer | **33B 参数**稠密单流 Transformer；模态专属部分主要在输入输出层及 AdaLN；视频/音频 latent 联合预测 |
| H3-Context-IR | 托管多模态理解与指令结构化服务，不包含在本地开权重发布内 |
| H3-Regenerate-2K | 通过原始上下文和 768p 输出重新生成 2K；并非传统的单独超分模块，目前依赖官方服务 |

**可复现边界：** 官方 README 的 H3-Base 公开两个任务特定权重（FL2VA、Ref2VA）及 768p 本地推理参考；完整 2K 工作流需要官方 Context-IR 与 Regenerate API。仓库首发推理仅含 full attention，原生 sparse attention 实现不随首发提供。以上为模型卡和 README 的架构核对，并非本次运行性能实测。

## 系统结构

### 三模块流水线（官方）

```mermaid
flowchart LR
  ctx["用户多模态 prompt\n+ 参考图/视/音"]
  ir["H3-Context-IR\n（托管 / API）"]
  base["H3-Base\n768p 联合 AV"]
  regen["H3-Regenerate-2K\n（部分未开源）"]
  out["2K 音视频"]

  ctx --> ir --> base --> regen --> out
  base --> out768["768p 输出"]
```

## 源码运行时序图

对齐 [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3)（`199b7d0e`）开源本地推理路径（Comfy / 脚本）：

```mermaid
sequenceDiagram
  autonumber
  participant User as 用户 / Comfy 图
  participant Enc as Qwen3-VL H3-Encoder
  participant DiT as H3-Omni Transformer
  participant VAE as Video + Audio VAE
  participant Out as 帧 + AUDIO

  User->>Enc: 文本 + 条件帧/参考
  Enc->>DiT: packed multimodal sequence
  loop Dual sigma sampler
    DiT->>DiT: 联合 denoise AV latent
  end
  DiT->>VAE: decode
  VAE->>Out: IMAGE + 32kHz stereo
```

## 工程实践

| 路径 | 适用 | 注意 |
|------|------|------|
| **官方 HF + GitHub 脚本** | 研究/对齐论文 | 读 **Full 2K Workflow**；Context-IR 调 API |
| **ComfyUI-RH 插件** | 本地 24GB INT8 | 权重 `Gluttony10/MiniMax-H3-INT8-CONVROT` ~95GiB |
| **RunningHub Camp** | 免本地 GPU | [RH Enhanced 项目页](../../sources/sites/runninghub-rh-enhanced-h3-camp.md)；API 需 `workflowId` + Key |
| **Hailuo / platform.minimax.io** | 产品/API | 与开源权重并行，非同一 SLA |

**RunningHub RH Enhanced（Camp）：** URL `https://rhtv.runninghub.cn/projects/camp/view/2103108085243867138`。入库日 SPA **无法无 token 抓取正文**；同生态公开 **All-In-One** 工作流说明提到 **合并 T2V/I2V/参考**、**两段式 latent 放大 (~1080p)**、缓解 turbo LoRA 塑料感与高运动糊——可作为 Camp **能力策展参照**（是否同一 JSON 需登录 UI 核对）。

## 第三方稀疏注意力加速（独立论文）

[**Spark-H3（arXiv:2611.24256）**](paper-spark-h3.md) 是面向 MiniMax-H3 的第三方免训练推理后端：Reblock 重排注意力 token，Reweight 修正压缩 KV 注意力质量；官方论文 Table 1 的 10% exact-block density 在固定 20-step、1344×768 条件下报告 **DiT 2.49×**，非端到端加速。Spark-H3 已开源推理核、Ref2VA 与 ComfyUI 集成，但**不分发 MiniMax-H3 基础权重**；不改变本页所说的 MiniMax-H3 首发自身稀疏注意力模块开放边界。

## 360° 环绕 LoRA 选型

MiniMax-H3 生态中已有两种独立的第三方环绕适配器，条件路径不同，不能混用权重：

| 适配器 | 基座与条件 | 用途 | 已知限制 |
|------|------|------|------|
| [MATLOWAI ORB360 + CardSpin](./minimax-h3-orb360-cardspin.md) | Ref2VA；1–4 张带角度/时间标注的参考图 | step 1500 纯轨道版偏向清晰 360° 环绕；CardSpin 另加卡片式旋转 | 训练主体为灰背景 Blender 物件；实拍图的高度控制未稳定；CardSpin 会降低细节 |
| [Pablo Dawson 360 Orbit](./minimax-h3-360-orbit-lora.md) | FL2VA；同一张图作为首帧和尾帧 | 闭合环绕并返回起始视角，适合制作可拼接片段 | 训练集为 28 条人类 Gaussian Splatting 轨道，其他主体和视频规格未经验证 |

两者均依赖 MiniMax-H3 权重，模型卡标注 MiniMax H3 Community License Agreement。用于机器人合成数据时，应额外检查视角几何、标注和物理一致性；环绕视频本身不提供机器人状态或动力学监督。

## 局限与风险

- **许可：** Community License **不是** MIT/Apache；产品化前须 legal 阅读 `LICENSE`。
- **2K / Context-IR：** 开源仓 **不完整**；复现官网质量需 **开放平台 API** 或等待后续开源。
- **Physical AI：** HarnessEval-W 上强 **Intentional/Physical** 仍落后于 Wan 2.7 等；**不能**默认替代 Cosmos/Isaac 物理仿真。
- **机器人闭环：** 生成视频用于 **数据增广 / 预览** 时，须另做 **物理一致性、动作标签、标定** 管线。

## 关联页面

- [MoRA-World](./mora-world.md)：基于H3冻结33B骨干适配混合神经机器人仿真。

- [MiniMax H3-Image](./minimax-h3-image.md) — 同源单流 DiT 设计的静态图像生成与编辑分支，使用不同检查点及许可证
- [ComfyUI](./comfyui.md) — 节点图运行时；H3 为 Partner 卡片之一
- [HarnessEval-W](./paper-harnesseval-w.md) — 330 例 Prompt I2V 主榜
- [Cosmos 3](./cosmos-3.md) — Physical AI 全模态 WM 对照
- [Video as Simulation](../concepts/video-as-simulation.md) — 生成视频当仿真素材的判据
- [生成式数据增广](../methods/generative-data-augmentation.md) — 合成视觉数据入口
- [世界模型训练环分类](../overview/robot-world-models-training-loop-taxonomy.md)

- [视频生成与编辑](../methods/video-generation-workflow.md)：对照生成条件与时间一致性。

## 参考来源

- [MiniMax H3 官方博客归档](../../sources/sites/minimax-h3-blog.md)
- [MiniMax-H3 仓库归档](../../sources/repos/minimax-h3.md)
- [ComfyUI-RH-MiniMax-H3 插件归档](../../sources/repos/comfyui-rh-minimax-h3.md)
- [RunningHub RH Enhanced Camp 归档](../../sources/sites/runninghub-rh-enhanced-h3-camp.md)

## 推荐继续阅读

- [MiniMax H3 GitHub README](https://github.com/MiniMax-AI/MiniMax-H3)
- [Hugging Face MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [RunningHub ComfyUI-RH-MiniMax-H3](https://github.com/RH-RunningHub/ComfyUI-RH-MiniMax-H3)
- [HarnessEval-W 论文实体](./paper-harnesseval-w.md)
