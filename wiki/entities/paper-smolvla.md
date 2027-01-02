---
authors:
  - "Mustafa Shukor"
  - "Dana Aubakirova"
  - "Francesco Capuano"
  - "Pepijn Kooijmans"
  - "Steven Palma"
  - "Adil Zouitine"
  - "Michel Aractingi"
  - "Caroline Pascal"
  - "Martino Russi"
  - "Andres Marafioti"
  - "Simon Alibert"
  - "Matthieu Cord"
  - "Thomas Wolf"
  - "Remi Cadene"
institutions: [huggingface, sorbonne, valeo-ai, ens-paris-saclay]
type: entity
project_id: smolvla
tags:
  - paper
  - vla
  - lightweight
  - flow-matching
  - lerobot
  - open-source
status: complete
updated: 2027-01-02
arxiv: "2506.01844"
code: https://github.com/huggingface/lerobot
weights: https://huggingface.co/lerobot/smolvla_base
related:
  - ./paper-flow-matching-generative-modeling.md
  - ./paper-rcl-2303-15343-sigmoid-loss-for-language-image-pre-training.md
  - ./paper-act.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../entities/lerobot.md
  - ../entities/paper-ros2smolvla.md
  - ../entities/paper-smolvla-onnx-libero.md
  - ../entities/paper-mamba-smolvla-expert.md
  - ../entities/paper-pi0.md
  - ../entities/paper-openvla.md
  - ../overview/vla-history-rt1-to-molmoact-technology-map.md
  - ../overview/embodied-algorithm-stack-2026-vla-diffusion-rl-world-model.md
sources:
  - ../../sources/models/smolvla-base.md
  - ../../sources/papers/smolvla_arxiv_2506_01844.md
  - ../../sources/blogs/x_starlitmatcha_vla_history_rt1_to_molmoact2_2026-11-01.md
  - ../../sources/repos/lerobot.md
  - ../../sources/blogs/wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md
summary: "SmolVLA（arXiv:2506.01844）：SmolVLA 是小而高效、由社区数据驱动的 VLA：可在单 GPU 上训练、在消费级 GPU 甚至 CPU 上部署，并用解耦感知/动作预测与执行的异步推理栈提高控制频率。"
original: ../../sources/papers/smolvla_arxiv_2506_01844.md
---

# SmolVLA

**SmolVLA**（[arXiv:2506.01844](https://arxiv.org/abs/2506.01844)，[GitHub](https://github.com/huggingface/lerobot)）是 [Khushi 的 VLA 演进长文](https://x.com/starlitmatcha/status/2116918927913804223) 中单独成节介绍的模型之一。现以 24 页 v1 全文、官方模型卡与固定提交源码为准；长文仅为发现线索。原始作者为 Mustafa Shukor 等 14 人（Hugging Face、Sorbonne University、valeo.ai、ENS Paris-Saclay），非 Black 等。

> 署名核对：[arXiv:2506.01844v1 原文](https://arxiv.org/html/2506.01844v1)（2027-01-02）。机构：Hugging Face、索邦大学、valeo.ai、巴黎萨克雷高等师范学校。原文首页的 14 位作者和四家机构；使用原拼写。

## 一句话定义

**SmolVLA 是小而高效、由社区数据驱动的 VLA：可在单 GPU 上训练、在消费级 GPU 甚至 CPU 上部署，并用解耦感知/动作预测与执行的异步推理栈提高控制频率。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |
| VLM | Vision-Language Model | 视觉语言模型 |
| SigLIP | Sigmoid Loss for Language-Image Pre-training | 图文匹配视觉编码器 |

## 为什么重要

- 在长文的演进线里属于「轻量、可微调的 flow-matching 路线」。
- 摘要要点：论文摘要称：SmolVLA 是 small、efficient、community-driven 的 VLA，大幅降低训练与推理成本且保持有竞争力的性能；设计为可单 GPU 训练、消费级 GPU 或 CPU 部署；引入异步推理栈，使感知与动作预测与动作执行解耦，配合 chunked 动作生成获得更高控制率；性能可比 10 倍大的 VLA；并开源全部代码、预训练模型与训练数据。

## 流程总览

```mermaid
flowchart TD
    A["多路 RGB 图像<br/>（仅全局图，无 tiling）"] --> B["SigLIP 视觉编码 + pixel shuffle<br/>每帧 ≤64 个视觉 token"]
    L["语言指令"] --> T["文本 tokenize"]
    S["传感运动状态"] --> P["线性层投影为 1 个 state token"]
    B --> D["SmolLM2 语言解码器<br/>（只取前 N=L/2 层特征）"]
    T --> D
    P --> D
    D --> F["VLM 特征 + 线性投影对齐"]
    F --> X["Flow Matching action expert<br/>交错 cross-attention / causal self-attention"]
    N["噪声动作 A^τ"] --> X
    X --> C["动作 chunk A_t"]
    C --> Q["RobotClient 动作队列"]
    Q -->|"|A_t|/n < g 时发送新观测"| PS["PolicyServer 异步推理"]
    PS -->|"新 chunk，重叠部分聚合"| Q
    Q --> E["逐步 PopFront 执行 a_t"]
```

图依据：论文 §3.1 模型结构、§3.3 异步推理（Algorithm 1 / Fig.2）。

## 长文的讲法（作者表述）

文章把它作为「真正能拿来微调」的轻量选项：约 450M 参数（约为 OpenVLA 的 1/16），真实世界基础模型在不足 3 万条社区共享数据 episode 上预训练；基于 SmolVLM2（SigLIP 图像编码器 + SmolLM2 语言模型），与 π0 一样用 flow matching 输出连续动作 chunk；只用 VLM 语言解码器的前一半层、每图压缩为 64 个视觉 token；异步推理在执行当前 chunk 时就请求下一个 chunk，文章称吞吐大约翻倍、等待减少，代价是排队的动作基于更早的观测。

## 核对

- **arXiv：** [2506.01844](https://arxiv.org/abs/2506.01844)（提交 2025-06-02），作者：Shukor, Aubakirova, Capuano, Kooijmans, Palma, Zouitine 等（arXiv 摘要页前 6 位）
- 论文摘要与文章一致的部分：小型、社区数据、异步推理、flow matching 之外的「10 倍更大 VLA 可比」；文章里的 450M、前一半层、64 token、「吞吐翻倍」等具体数字来自文章，未在摘要中核对。lerobot 仓库 README 的 VLA 模型列表含 SmolVLA（文档 policy_smolvla_README），仓库 git ls-remote 可达。
- 论文 §4.3 正文核对：主模型 450M 参数（其中动作专家约 100M），只用 VLM 内 LLM 的前 16 层，动作 chunk n=50，flow matching 推理固定 10 步；预训练冻结 VLM、只训动作专家。§4.6 实测异步推理把 Pick-Place 平均完成时间从 13.75 s 降到 9.7 s（论文称约快 30%），60 s 定时内完成 19 次 vs 9 次——文章的「吞吐大约翻倍」对应的是后一个定时计数口径。
- 2026-11-07 通读补充：论文 §3.1 确认不做图像切块、每帧限制 64 个视觉 token。**训练目标符号：** 论文沿用 $A^\tau=\tau A+(1-\tau)\epsilon$（$\tau$ 取 Beta 分布），但文字把目标场写成 $u=\epsilon-A$，按该插值式对 $\tau$ 求导应为 $A-\epsilon$，原文自身不一致，实现须以代码为准。

## 评测

以下数字均来自论文 §4.5–4.6（Table 2–5、Fig.5），成功率单位 %：

| 设置 | SmolVLA (0.45B) | 主要对照 | 备注 |
|------|-----------------|----------|------|
| LIBERO 平均（Spatial/Object/Goal/Long） | 87.3 | π0 (3.3B，机器人数据预训练) 86.0；OpenVLA (7B) 76.5 | SmolVLA 不做机器人数据预训练，仅 VLM 初始化 |
| Meta-World 平均（Easy→Very Hard） | 57.3 | π0 (3.5B) 47.9；TinyVLA 31.6 | 2.25B 版本达 68.24 |
| 真机 SO-100 三任务平均（多任务训练） | 78.3 | π0 (3.5B) 61.7；ACT（单任务）48.3 | Pick-Place / Stacking / Sorting = 75 / 90 / 70 |
| 真机 SO-101 Pick-Place-Lego（单任务，ID / OOD） | 90 / 50 | ACT 70 / 40 | SO-101 数据未参与预训练 |
| 社区数据预训练消融（SO-100 平均） | 78.3（有预训练） | 51.7（无预训练，多任务）；40（无预训练，单任务） | Table 5 |
| 同步 vs 异步推理（SO-100 平均成功率） | 异步 73.3 | 同步 78.3 | 成功率相近，异步完成时间约快 30% |

- **消融（LIBERO，Table 6–13）：** 交错 cross/self-attention（85.5）优于单用 CA（79.0）或 SA（74.5）；动作 token 间因果注意力优于双向；flow matching（80.25）优于 L1 回归（75.25）；状态喂给 VLM（prefix）优于喂给动作专家；chunk 大小 10–50 较均衡，每 1–10 步刷新观测明显好于整段执行完再刷新。
- **评测口径注意：** 真机成功率是**子任务分段计分**（如 Pick-Place 抓到 0.5、放入 0.5），仿真才是二值成功；π0 真机是在目标数据上微调、ACT 是逐任务从零训练，三者训练口径不同。

## 与其他工作对比

| 维度 | SmolVLA（本页） | [π0](./paper-pi0.md) | [OpenVLA](./paper-openvla.md) | [ACT](./paper-act.md) |
|------|-----------------|------|---------|-----|
| 参数量 | 0.45B（动作专家约 0.1B） | 3.3B | 7B | 约 80M |
| 动作生成 | flow matching 连续 chunk | flow matching 连续 chunk | 离散动作 token 自回归 | CVAE 回归 chunk |
| 预训练数据 | 约 23k 条社区 SO-100 轨迹（单一本体） | 约 1 万小时跨本体数据 | 约 100 万条轨迹（OXE） | 无（逐任务从零训） |
| 部署门槛 | 单 GPU 训练，消费级 GPU / CPU 推理 | 需较大显存 | 需较大显存 | 轻量 |
| 推理栈 | 内置异步推理（观测/预测与执行解耦） | 同步 | 同步 | 同步 |

- **与 π0 的关系最近：** 同为「VLM + flow matching 动作专家」，SmolVLA 的取舍是砍 VLM 深度、压视觉 token、冻结骨干；论文称相对 π0 训练快约 40%、显存省 6 倍，但 LIBERO 上只与机器人预训练版 π0 打平，并未全面超越。
- **与 ACT 的分工：** ACT 是单任务小模型基线；SmolVLA 证明了在同样低成本硬件（SO-100/101）上，语言条件多任务 VLA 已可以超过单任务 ACT。
- **异步推理不绑定模型：** 论文 §5 明确它与模型无关，任何输出动作 chunk 的策略（包括 [action chunking](../methods/action-chunking.md) 系）都能套用。

## 源码运行时序图

以下依据 LeRobot 固定提交 `9e5ee9859480e425a97a6836bb3fee479539beb5` 的 `src/lerobot/policies/smolvla/`，节点均为该提交里真实存在的文件/类/函数（本次已通读 `modeling_smolvla.py`、`smolvlm_with_expert.py`、`processor_smolvla.py`、`configuration_smolvla.py` 与 `inference/sync.py`）。

### 训练（`lerobot-train`）

```mermaid
sequenceDiagram
    autonumber
    participant T as scripts/lerobot_train.py<br/>train()
    participant F as policies/factory.py<br/>make_policy / make_pre_post_processors
    participant PP as processor_smolvla.py<br/>make_smolvla_pre_post_processors
    participant P as modeling_smolvla.py<br/>SmolVLAPolicy.forward
    participant M as VLAFlowMatching.forward
    participant E as smolvlm_with_expert.py<br/>SmolVLMWithExpertModel.forward
    T->>F: policy.type=smolvla，建策略与前后处理器
    F->>PP: 重命名 → 加 batch 维 → NewLineTaskProcessorStep → TokenizerProcessorStep → 设备 → 归一化
    T->>PP: _preprocess_dataset_batch(batch)
    T->>P: update_policy → policy(batch)
    P->>P: prepare_images / prepare_state / prepare_action
    P->>M: forward(images, lang, state, actions)
    M->>M: make_flow_matching_inputs 得到 x_t 与目标速度 u_t
    M->>M: embed_prefix（图像+语言+state）与 embed_suffix（含时间嵌入的带噪动作）
    M->>E: inputs_embeds=[prefix, suffix]
    E-->>M: suffix 输出，逐层交错 forward_attn_layer / forward_cross_attn_layer
    M-->>P: action_out_proj 得速度 v_t，MSE(u_t, v_t)
    P-->>T: 按 action_is_pad 掩码后求均值 loss
```

### 推理（`lerobot-rollout`，同步引擎）

```mermaid
sequenceDiagram
    autonumber
    participant R as scripts/lerobot_rollout.py<br/>rollout()
    participant C as rollout/context.py<br/>build_rollout_context
    participant I as inference/sync.py<br/>SyncInferenceEngine.get_action
    participant P as SmolVLAPolicy.select_action
    participant M as VLAFlowMatching.sample_actions
    participant E as SmolVLMWithExpertModel.forward
    R->>C: 载入 --policy.path，make_pre_post_processors，create_inference_engine
    loop 每个控制周期
        R->>I: get_action(obs_frame)
        I->>I: prepare_observation_for_inference → preprocessor
        I->>P: select_action(observation)
        alt 动作队列为空
            P->>M: _get_action_chunk → sample_actions
            M->>E: forward(inputs_embeds=[prefix,None], use_cache) 缓存图像/语言 KV
            loop num_steps=10 次 euler_integrate
                M->>E: denoise_step → forward(inputs_embeds=[None,suffix], past_key_values)
            end
            M-->>P: 动作 chunk（裁掉 padding 维）
            P->>P: 入队 n_action_steps 个动作
        end
        P-->>I: popleft 一个动作
        I-->>R: postprocessor 反归一化后的动作 → 发给机器人
    end
```

## LeRobot 实现要点

- **入口与权重：** `policy.type=smolvla`；预训练权重 [`lerobot/smolvla_base`](https://hf.co/lerobot/smolvla_base)（LeRobot 文档 `docs/source/smolvla.mdx` 称其为 450M 模型）；`configuration_smolvla.py` 默认 VLM 为 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`。
- **默认超参（读自 `configuration_smolvla.py`）：** `chunk_size=50`、`n_action_steps=50`、`num_steps=10`（flow matching 去噪步）、`num_vlm_layers=16`、`self_attn_every_n_layers=2`、`expert_width_multiplier=0.75`、`max_state_dim=max_action_dim=32`、输入图 resize-with-pad 到 512×512、`freeze_vision_encoder=True`、`train_expert_only=True`。与论文 §3.1 的「只取前 16 层、n=50、10 步」一致；论文也写动作专家隐层宽度为 VLM 的 0.75×，与 `expert_width_multiplier=0.75` 一致。
- **交错注意力在代码里的样子：** `SmolVLMWithExpertModel.forward` 中，`layer_idx % self_attn_every_n_layers == 0` 的层走 `forward_attn_layer`（自注意力），其余走 `forward_cross_attn_layer`（专家对 VLM KV 做交叉注意力）；填充 KV cache 的那次前向全部走自注意力。
- **推理加速：** `sample_actions` 先对 prefix（图像+语言+state）跑一次并缓存 KV，再用 `euler_integrate` 反复只算 suffix；`select_action` 用 `_queues[ACTION]` 队列逐步弹出。
- **⚠ 与上文流程图/论文异步栈的版本差异：** 论文 §3.3 与本页「流程总览」里的 `RobotClient / PolicyServer` 是论文/旧版 `lerobot.async_inference` 的叫法；在上述固定提交里该目录已不存在，`docs/source/remote_inference.mdx` 明确写「`lerobot[async]` extra 与 `lerobot.async_inference` 已被 `lerobot[remote]`、`lerobot-policy-server`、`lerobot-rollout --inference.type=remote` 取代，旧的 chunk 阈值与聚合权重不可直接沿用」。因此异步推理现在对应 `src/lerobot/remote_inference/`（`RemoteClient`、`PolicyServer`）与 `inference/rtc.py`，不是论文里的同名类。
- **限制：** 默认冻结视觉编码器、只训动作专家，微调时相机键需用 `--rename_map` 对齐 `camera1/2/3`（见 `docs/source/smolvla.mdx`）；RTC 路径下不支持 `select_action`（代码里 `assert not self._rtc_enabled()`），须走 `predict_action_chunk`。
- **LeRobot 侧未复现论文数字：** 本页评测表全部来自论文；LeRobot 仓库未提供与之对应的复现表（SmolVLA 的 docs 未列 LIBERO 成功率）。

## 2026-12-26 官方基座输入输出与约定复核

| 接口 | 固定权重 config.json |
|---|---|
| 观测 | 一帧 6 维 state，camera1/2/3 均为三通道 256×256，内部 resize-with-pad 512×512；语言 task 最长48 tokens |
| 输出 | 外部 action 6 维，每次生成 50×6，默认执行 50 步；内部 state/action padding 至32维，不代表32个关节 |
| 推理 | 10 步 Euler；16 VLM 层、专家宽度 0.75 |
| 处理 | state/action mean/std、视觉 IDENTITY、动作反归一化；camera 名称与实际 schema 必须对齐 |
| 权重 | [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) 非 gated，Apache-2.0，模型主体 906,712,520 bytes；非显存实测 |

当前代码固定 9f4476652dc4371618fcbe1607620e2e3b9e46a2；`common/flow_matching.py` 的 NOISE_AT_ONE 明确 x(t)=t·noise+(1−t)·action，目标速度 noise−action，积分从1到0（dt=-1/N）。这与原文插值式时间方向不一致，已用源码判定部署约定。模型卡先计算 batch=preprocess(frame) 又将 frame 而非 batch 送进 select_action；照抄可能缺 token 等字段，实际应对照处理器调用。当前普通 select_action 仅在队列耗尽时生成新 chunk；RTC 使用 predict_action_chunk，不等同论文 §3.3 异步服务。

原文 §3.2/Table 1 声称 481 数据集、22.9K episodes、10.6M frames；表注误写 10M episodes；附录 A.1 文本抽取 532 个唯一 owner/repo 字符串，未证明全部参与预训练，需按训练 manifest 进一步核对。§4.3 原实验预训练 4 GPU，约30k GPU 小时为项目总消耗；单卡可训练不等于单卡复现全部预训练。官方文档以 50 条示范及 A100 单卡约4小时20k step 微调作为起点，不是任意本体性能承诺。

[基座模型归档](../../sources/models/smolvla-base.md) 包含配置、处理器与公开权重边界。

## 结论

**SmolVLA 把「flow-matching VLA」压到 0.45B、单本体社区数据也能训出可用策略，是低成本硬件上可复现的 VLA 基线，而不是大模型的替代品。**

- 0.45B 参数在 LIBERO（87.3）与 SO-100 真机（78.3）上与 3B 级 π0 打平或更好
- 社区数据预训练是关键：真机平均从 51.7 提到 78.3
- 异步推理成功率相近、完成时间约快 30%，且与模型无关、可迁移
- 局限（论文 §5.1）：预训练只有 SO-100 单一本体、约 23k 轨迹；主要验证短时程任务；VLM 骨干偏 OCR/文档预训练，未必最适合机器人

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Flow Matching 原始论文](./paper-flow-matching-generative-modeling.md)（动作专家基础）
- [SigLIP](./paper-rcl-2303-15343-sigmoid-loss-for-language-image-pre-training.md)（SmolVLM2 视觉编码基础）
- [ACT](./paper-act.md)（独立的双臂基线）

- [vla](../methods/vla.md)
- [action-chunking](../methods/action-chunking.md)
- [flow-matching-embodied-policy](../concepts/flow-matching-embodied-policy.md)
- [lerobot](../entities/lerobot.md)
- [paper-ros2smolvla](../entities/paper-ros2smolvla.md)
- [paper-smolvla-onnx-libero](../entities/paper-smolvla-onnx-libero.md)
- [paper-mamba-smolvla-expert](../entities/paper-mamba-smolvla-expert.md)
- [paper-pi0](../entities/paper-pi0.md)
- [paper-openvla](../entities/paper-openvla.md)
- [vla-history-rt1-to-molmoact-technology-map](../overview/vla-history-rt1-to-molmoact-technology-map.md)

## 参考来源

- [官方基座权重与接口归档](../../sources/models/smolvla-base.md) / [官方 SmolVLA 文档](https://huggingface.co/docs/lerobot/smolvla)

- [smolvla_arxiv_2506_01844.md](../../sources/papers/smolvla_arxiv_2506_01844.md)
- [x_starlitmatcha_vla_history_rt1_to_molmoact2_2026-11-01.md](../../sources/blogs/x_starlitmatcha_vla_history_rt1_to_molmoact2_2026-11-01.md)
- [lerobot 仓库归档](../../sources/repos/lerobot.md)：固定提交 `9e5ee98…` 的 `policies/smolvla/` 源码与 `docs/source/smolvla.mdx`、`remote_inference.mdx`
- [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- [arXiv PDF](https://arxiv.org/pdf/2506.01844)（24 页）：2026-11-07 读完摘要、§1 引言、§2 相关工作、§3 方法（模型结构、社区数据预训练、异步推理）、§4 实验（Table 2–13、Fig.5）、§5 讨论与局限；附录 A.1 现已补读提示词和完整清单，未逐库下载核对

## 推荐继续阅读

- [vla](../methods/vla.md)
- [action-chunking](../methods/action-chunking.md)
