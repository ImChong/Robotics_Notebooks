---
type: entity
project_id: kimodo-qwen-adapter
tags: [repo, motion-generation, text-to-motion, diffusion, retargeting, quantization, deployment]
status: complete
updated: 2026-12-22
code: https://github.com/ubaada/kimodo-qwen-adapter
repository_owner: ubaada
original:
  - ../../sources/repos/kimodo-qwen-adapter.md
sources:
  - ../../sources/repos/kimodo-qwen-adapter.md
related:
  - ./kimodo.md
  - ./kimodo-cpp.md
  - ../methods/diffusion-motion-generation.md
  - ../methods/motion-retargeting-gmr.md
summary: "社区开发者 ubaada 以 Qwen3-Embedding-0.6B + LoRA/MLP 替代 Kimodo-SOMA-RP-v1.2 的 Llama-3-8B 文本编码器，兼容 4096 维文本条件；双端 NF4 量化实测报告 0.85 GB 常驻显存，并提供已绑定骨架的 GLB 动画重定向。"
---

# Kimodo Qwen Adapter（低显存文本编码适配与 GLB 动画重定向）

- [社区代码仓库](https://github.com/ubaada/kimodo-qwen-adapter) · [作者模型卡及权重](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter) · [16 组合动画对比](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)
- [NVIDIA 上游 Kimodo](https://github.com/nv-tlabs/kimodo) · [上游 SOMA-RP-v1.2 权重](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2)

## 一句话定义

不重新训练 Kimodo 运动模型，而把小型 Qwen 文本编码器的输出投影到原 Llama LLM2Vec 的条件空间，再使用低精度推理及骨架重定向生成动画。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LoRA | Low-Rank Adaptation | 低秩参数适配 |
| MLP | Multi-Layer Perceptron | 把 1024 维映射为 4096 维 |
| NF4 | NormalFloat4 | 4 位权重量化格式 |
| VRAM | Video Random Access Memory | 显存；常驻分配量与峰值不同 |
| GLB | Binary glTF | 包含模型与动画的二进制格式 |
| TMR | Text-to-Motion Retrieval | 文本与动作联合嵌入评估 |
| MPJPE | Mean Per Joint Position Error | 逐关节位置平均距离 |

## 为什么重要

Kimodo 的显存高开销主要来自 8B 文本编码器，不仅是运动扩散网络。替换文本塔有机会在普通显卡中同时常驻文本与运动模型，而不是每次移动模型。但 0.85 GB 是作者划定条件下的模型分配量，不能直接当作整段动画生成的峰值或硬件需求。其输出是人体运动学动画，还需独立的机器人重定向和控制策略才可能用于机器人参考动作。

## 核心原理

### 数据与训练

作者仓库 `train/prepare_data.py` 收集文本描述（HumanML3D、Motion-X++、COCO、NLI、ShareGPT4V、Wikipedia），并提取 Kimodo root/body 两个固定的 `embed_text` 线性层。模型卡称约 28.8 万文本；这不是 28.8 万条新动捕轨迹。训练代码预计算 Llama-3-8B LLM2Vec 教师向量，然后先训练 MLP，再联合训练 rank 32 LoRA 与 MLP。损失包含 4096 维特征 MSE、余弦对齐、两条冻结的 1024 维 root/body 投影对齐；联合阶段还有 batch 内余弦关系矩阵损失。

### 输入与输出

- `QwenKimodoEncoder.encode_raw`：输入为一批文本；左填充、截断至 256 token；取末有效 token 的 1024 维输出并做 L2 归一化。
- `KimodoProjector`：1024→2048→2048→4096 的 MLP；适配器包含约 20.2M LoRA 与 14.7M projector 参数。67 MB 是适配权重，不包含独立的约 1.2 GB Qwen 权重或运动模型。
- `QwenKimodoEncoder.__call__` 输出 `[B,1,4096]` 条件和长度列表（单字符串为 `[1,4096]` 与 1）；空文本使用零向量。条件供冻结的 Kimodo root/body 去噪器使用，不是关节状态或电机指令。
- `generate_master_clips` 使用 SOMA77，默认 150 帧、50 步去噪、30 fps；由局部旋转与关节位置组装 NPZ（全局旋转 `[T,77,3,3]`、根位置 `[T,3]`、`soma_hip_y`、`fps`、`prompt`）。30 fps 是生成动画采样率，不是机器人控制频率。
- `bake_clips_into_glb` 要求 GLB 已有 skin/skeleton，包括名字匹配和拓扑回退，可通过 JSON 显式映射骨骼。使用休止位姿、朝向和髋部尺度调整，写 root 平移与已映射骨骼局部四元数轨；不自动绑骨、不保证复杂异形或手指动作、接触与动力学。

### 量化边界

`q4` 使用 bitsandbytes 的 NF4 权重量化、BF16 计算。Qwen 主干和 Kimodo 合格的线性层/自注意力投影分别量化；MLP/LoRA 与其他计算并非全部为 4 bit。动作用的部分骨架与扩散数学保留 FP32，非端到端统一 4 位计算。q8 组合反而可能降低去噪质量，不能按位宽简单排序。

## 系统结构

```mermaid
flowchart LR
    P["文本 prompt"] --> Q["Qwen3-Embedding-0.6B + LoRA"]
    Q --> E["末 token 归一化：1024D"]
    E --> M["MLP：4096D"]
    M --> K["冻结 Kimodo SOMA-RP"]
    K --> N["SOMA77 NPZ，30 fps"]
    N --> B["CPU 骨骼映射与动画烘焙"]
    G["已有绑定骨架的 GLB"] --> B
    B --> O["带动画轨的 GLB"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as kimodo_glb.py
    participant E as QwenKimodoEncoder
    participant K as Kimodo
    participant N as NPZ
    participant B as GLB Bake

    C->>E: from_pretrained(config, adapter, quant)
    C->>K: load_model(text_encoder=E)
    C->>K: quantize_kimodo(mode)
    C->>K: generate_master_clips(prompt, frames, steps)
    K->>E: encode_raw(texts)
    E-->>K: 4096D condition + lengths
    K-->>C: local_rot_mats, posed_joints
    C->>N: global rotations, root position, fps
    C->>B: bake_clips_into_glb(GLB, clips)
    B->>B: bone map, rest pose, facing, root scale
    B-->>C: translation and rotation animation tracks
```

`generate`/ `bake` 可分开运行以复用运动，不必每换角色重新做 GPU 推理。以上根据公开代码静态核对，并未执行 GPU 模型。

## 实验与评测

作者报告两套不同数据协议，不得混算：

| 配置与协议 | 显存（作者口径） | TMR 文本-动作相似度 | R@1 |
| --- | ---: | ---: | ---: |
| 64 条，Llama-3-8B + Kimodo FP32 | 约 17.2 GB | 0.8329 | 67.2% |
| 64 条，Qwen BF16 + Kimodo FP32 | 2.43 GB | 0.8226 | 67.2% |
| 32 条复杂长动作，Llama + FP32 | 17.20 GB | 0.7791 | 65.6% |
| 32 条复杂长动作，Qwen BF16 + Kimodo BF16 | 1.86 GB | 0.7771 | 62.5% |
| 32 条复杂长动作，Qwen NF4 + Kimodo NF4 | 0.85 GB | 0.7796 | 68.8% |
| 32 条复杂长动作，Qwen NF4 + Kimodo INT8 | 1.02 GB | 0.6974 | 46.9% |

64 条测试中 R@5 均为 93.8%，R@10 为 96.9% vs 95.3%。相同随机种子的动作与教师并不一致：动作嵌入相似度 0.9046，MPJPE 0.232 m。32 条量化测试是 300 帧/10 秒的多阶段文本；不可把检索指标视为物理成功率或所有动画质量完全不变。

**显存测量细节：** `train/evaluate.py` 在模型载入后、生成前读取 `torch.cuda.memory_allocated()/1e9`。它不测 `max_memory_allocated`、缓存保留量、载入时峰值、推理中间激活或其他进程显存。32 条量化图表同样标为两模型合计 VRAM，但未找到公开的独立扫表执行脚本和峰值日志。

**评测可复现性：** README 报告 64 条为 18 官方 demo + 46 HumanML3D；仓库 `evaluate.py` 则默认取 `val_prompts.txt` 前 64 条，且使用预计算教师 embedding。这份脚本不直接测 Llama 同时常驻显存，也未验证那 18/46 个文本列表完全一致。

## 工程实践

- 以用户的 RTX 3070 8 GB 为例，2.43 GB 常驻值提示有希望先尝试 BF16 组合；需实测载入峰值、不同帧数/批次下的峰值与完整动画时延，不能由作者结果保证本机运行。
- 先生成一段参考动作并检查骨骼、单位、朝向与帧率，再将其烘焙到同一角色和异构角色；机器人参考动作还需专用重定向、接触和跟踪验收。
- 默认 CLI 使用 `bf16` 同时配置两模块；别把 64 条实验的 Qwen BF16 + Kimodo FP32 的 2.43 GB 数据当作默认 CLI 精确复现值。

## 局限与来源许可

- 社区项目作者为 GitHub 账户 **ubaada**，不是 NVIDIA 官方新版本。公开目标为 SOMA-RP-v1.2；不直接声称支持 Kimodo-G1。
- 项目 README 与 HF 模型卡声明适配器 Apache-2.0；核对时 GitHub 根目录未见独立 LICENSE 文件。Qwen 权重、Kimodo 权重、Llama 教师和数据仍遵守各自许可。
- 无真实机器人部署实验；GLB 烘焙未加入机器人接触/平衡约束。生成质量指标由作者报告，未独立复现。

## 关联页面

- [Kimodo 原始模型](./kimodo.md) — 上游运动生成骨干、训练和约束。
- [kimodo.cpp](./kimodo-cpp.md) — 不同的低显存/本地 C++ 移植路线。
- [扩散运动生成](../methods/diffusion-motion-generation.md) — 去噪运动序列与文本条件。
- [GMR 通用动作重定向](../methods/motion-retargeting-gmr.md) — 机器人骨架重定向与本项目动画烘焙的区别。
- [运动生成纵深路线](../../roadmap/depth-motion-generation.md)

## 参考来源

- [代码、模型卡及评测图表的核对归档](../../sources/repos/kimodo-qwen-adapter.md)

## 推荐继续阅读

- [作者模型卡与量化图](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)：下载大小、训练来源与量化权衡。
- [动画烘焙实现](https://github.com/ubaada/kimodo-qwen-adapter/blob/main/kimodo_glb.py)：核对骨骼索引与动画路径。
