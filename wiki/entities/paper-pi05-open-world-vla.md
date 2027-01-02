---
type: entity
authors:
  - "Kevin Black"
  - "Noah Brown"
  - "James Darpinian"
  - "Karan Dhabalia"
  - "Danny Driess"
  - "Adnan Esmail"
  - "Michael Equi"
  - "Chelsea Finn"
  - "Niccolo Fusai"
  - "Manuel Y. Galliker"
  - "Dibya Ghosh"
  - "Lachy Groom"
  - "Karol Hausman"
  - "Brian Ichter"
  - "Szymon Jakubczak"
  - "Tim Jones"
  - "Liyiming Ke"
  - "Devin LeBlanc"
  - "Sergey Levine"
  - "Adrian Li-Bell"
  - "Mohith Mothukuri"
  - "Suraj Nair"
  - "Karl Pertsch"
  - "Allen Z. Ren"
  - "Lucy Xiaoyang Shi"
  - "Laura Smith"
  - "Jost Tobias Springenberg"
  - "Kyle Stachowicz"
  - "James Tanner"
  - "Quan Vuong"
  - "Homer Walke"
  - "Anna Walling"
  - "Haohuan Wang"
  - "Lili Yu"
  - "Ury Zhilinsky"
institutions: [physical-intelligence]
tags:
- paper
- vla
- physical-intelligence
- flow-matching
- hmi-papers
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2027-01-02
arxiv: '2504.16054'
project: https://www.pi.website/blog/pi05
code: https://github.com/Physical-Intelligence/openpi
code_scope: "openpi 中的 π₀.₅ 模型配置与流匹配微调/服务入口（pi05_base、pi05_libero、pi05_droid、pi05 模式）"
project_distinction: "π₀.₅ 论文 canonical 实体（arXiv:2504.16054）；与同仓的初代 π₀ 论文（paper-pi0，arXiv:2410.24164）及第三方/NVIDIA 边缘 TensorRT 部署教程（jetson-openpi-pi05-on-thor）相互独立。"
venue: HMI curated · 2025
summary: π0.5 通过异构数据协同训练与分层语义/动作推理，增强未见家庭环境中的长时程操作泛化；openpi 已开放部分代码和模型 checkpoint。
related:
- ./paper-activescale.md
- ../methods/pi0-policy.md
- ../methods/pi07-policy.md
- ../methods/vla.md
- ../concepts/foundation-policy.md
- ../entities/humanoid-motion-intelligence.md
- ./paper-emergent-transfer-cross-config.md
- ./paper-galaxea-g05.md
- ./paper-kai0.md
- ./paper-spd.md
- ./paper-indi.md
- ./paper-flashvla.md
- ./paper-clap-cross-embodiment.md
- ./paper-gpt-6-astra-embodied-policy.md
- ./robodojo.md
- ./robolab.md
- ./apxinf.md
- ./paper-autohorizon.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
- ../overview/embodied-algorithm-stack-2026-vla-diffusion-rl-world-model.md
original:
- ../../sources/papers/pi05_reading_arxiv_2504_16054.md
sources:
- ../../sources/papers/hmi_p059_pi05-open-world-vla.md
- ../../sources/repos/humanoid-motion-intelligence.md
- ../../sources/papers/chi0_kai0_arxiv_2602_09021.md
- ../../sources/papers/flashvla_arxiv_2608_27384.md
- ../../sources/papers/clap_arxiv_2608_27406.md
- ../../sources/sites/pi05-open-world-generalization.md
- ../../sources/repos/openpi.md
- ../../sources/repos/lerobot.md
- ../../sources/papers/rcl_awesome_wam_ref_a351afa5504418f3e26f_0-5-a-vision-language-action-model-with.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
- ../../sources/blogs/wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md
project_id: pi05-open-world-vla
---

# π0.5（HMI P059）

**π0.5**（*π0.5: A Vision-Language-Action Model with Open-World Generalization*，2025，[arXiv:2504.16054](https://arxiv.org/abs/2504.16054)）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P059**，主分类为 **世界模型、VLA与Agent**。官方资料：[项目页](https://www.pi.website/blog/pi05) · [论文 PDF](https://www.pi.website/download/pi05.pdf) · [openpi 代码仓](https://github.com/Physical-Intelligence/openpi)。本页编译自原论文、官方项目页与代码仓，并参考 HMI 策展解读，非原文镜像。

> 署名核对：[arXiv:2504.16054v1 论文首页](https://arxiv.org/pdf/2504.16054v1)（2027-01-02）。保留团体署名 Physical Intelligence 与首页列出的具名名单，不把团体当个人。

## 一句话定义

预训练用 FAST 离散动作吃异构数据，后训练再为目标本体接入连续 flow 专家；推理时先出语义子任务再高频生成动作块。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| FAST | Frequency-space Action Sequence Tokenization | 离散动作 token 化 |
| FM | Flow Matching | 连续动作专家生成 |
| BC | Behavior Cloning | 示范数据监督主线 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Flow matching很适合精细连续控制，但不方便与文本、网页问答和只有语义标注的数据用同一个自回归目标混合。π0.5先用FAST将连续动作压缩成离散token，与多本体轨迹、高层语义预测和web数据共同预训练。这个阶段的目标不是达到最精细的底层控制，而是建立场景、任务、本体和动作语义之间的广泛对应。
- 在 HMI 六条技术路线中属于 **世界模型、VLA与Agent**，是这条路线下可直接下钻的一页。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P059 |
| 年份 | 2025 |
| 分组 | 世界模型、VLA与Agent |
| 开源状态 | 部分开源（openpi；完整数据与训练管线未全部公开） |
| 原文 | https://arxiv.org/abs/2504.16054 |

## 核心原理

π0.5不是简单把π0换一批数据继续训练。它面向家庭移动操作的长时任务，把统一模型拆成两个训练阶段和两种推理节奏：预训练用离散表示吃下异构数据，后训练再为目标本体加入连续动作专家。执行时同一模型先产生语义子任务，然后以它为条件生成低层动作。

## 流程总览

```mermaid
flowchart TD
  subgraph PT["阶段一：预训练（全部离散 token，α=0）"]
    d1["多本体机器人数据<br/>动作经 FAST 编码为 token"] --> vlm["VLM Transformer<br/>交叉熵 next-token"]
    d2["高层语义子任务标注"] --> vlm
    d3["网页数据：字幕 / VQA / 检测"] --> vlm
  end
  subgraph PO["阶段二：后训练（加动作专家，联合损失）"]
    d4["移动操作数据（约 400 h）<br/>+ 人类口头指导"] --> mix["文本 CE + α·动作专家流匹配 MSE"]
    mix --> ae["Action Expert<br/>注意力使 FAST 与 flow 两种动作表示互不可见"]
  end
  PT --> PO
  subgraph INF["推理：两段式"]
    o["多路图像 + 关节状态（离散化为文本）<br/>+ 任务提示 ℓ"] --> hi["自回归生成高层子任务 ℓ̂<br/>如「pick up the plate」"]
    hi --> lo["以 ℓ̂ 为条件，动作专家<br/>10 步去噪生成动作块 a_t:t+H"]
    lo --> ex["执行动作块，读新观测再来一轮"]
  end
  PO --> INF
```

图依据：论文 Fig.3、§III-A/B（式 (1)、α 权衡、FAST+flow 联合训练、10 步去噪）。论文称本阶段二所用移动操作数据约 400 小时（§I）。

> LeRobot 注意：上图是**论文的完整配方**。LeRobot 的 `policies/pi05/` 只实现其中的「PaliGemma + flow-matching action expert」推理/微调路径，没有高层子任务文本生成，也没有 FAST 预训练损失（见下文「LeRobot 实现要点」）。

## 工程实践

π₀.₅ 的训练将来自不同机器人、一般视觉语言任务和高层语义标注等异构资料共同使用：离散 FAST 动作 token 可让 VLM 骨干学习机器人动作与语义任务，连续 flow-matching 专家负责精细动作生成。推理时先选择高层子任务，再条件化生成低层动作块；FAST token 是训练监督表示，不是部署时直接发送给电机的控制量。

| 检查项 | 建议 |
|--------|------|
| 一手来源 | 回 arXiv / DOI / 项目页核对数值与声明 |
| 开源边界 | 部分开源（openpi；完整数据与训练管线未全部公开） |
| 官方代码与权重 | [openpi](https://github.com/Physical-Intelligence/openpi) 提供 π₀.₅ 基础及 LIBERO、DROID checkpoint，并含训练、推理示例 |

## 源码运行时序图

### A. LeRobot 实现（固定提交 `9e5ee98…`，`src/lerobot/policies/pi05/`）

已通读 `modeling_pi05.py`、`processor_pi05.py`、`configuration_pi05.py`。训练与推理与 [π0](./paper-pi0.md) 同构，区别在于：state 离散成 256 桶写进文本提示；时间步不再拼进动作 token，而是经 `time_mlp_in/out` 作为 adaRMSNorm 条件 `adarms_cond`；没有 `state_proj`。

```mermaid
sequenceDiagram
    autonumber
    participant T as scripts/lerobot_train.py<br/>update_policy
    participant PP as processor_pi05.py<br/>make_pi05_pre_post_processors
    participant P as modeling_pi05.py<br/>PI05Policy
    participant M as PI05Pytorch
    participant G as PaliGemmaWithExpertModel.forward
    T->>PP: 重命名 → 加 batch 维 → (相对动作) → 归一化(QUANTILES)
    PP->>PP: Pi05PrepareStateTokenizerProcessorStep：state 分 256 桶并拼进提示词（Task / State / Action 三段）
    PP->>PP: TokenizerProcessorStep（PaliGemma 分词，max_length=200）
    T->>P: policy(batch) → forward
    P->>M: forward(images, tokens, actions, noise, time)
    M->>M: embed_prefix（图像 + 语言 token，可选 MEM 本体历史）
    M->>M: embed_suffix(noisy_actions, t) → action_in_proj + time_mlp → adarms_cond
    M->>G: inputs_embeds=[prefix, suffix]，adarms_cond=[None, cond]
    G-->>M: suffix_out → action_out_proj → v_t
    M-->>T: MSE(u_t, v_t)（可选训练期 RTC 前缀掩码）
    Note over P,M: 推理：PI05Policy.select_action → predict_action_chunk → PI05Pytorch.sample_actions<br/>先 prefix 前向缓存 KV，再 denoise_step × num_inference_steps(10)，与 π0 相同的队列取动作
```

### B. 官方原仓 openpi（2026-11-10 复核 main；非固定 commit）

`openpi` 已提供可运行 π₀.₅ **flow head** 微调和推理入口：README 的 `pi05_libero` 先运行 `scripts/compute_norm_stats.py`，再运行 `scripts/train.py`；可用 `scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=...` 启动推理服务。以下时序依据官方 `serve_policy.py`、`policy_config.py`、`policy.py`、`websocket_policy_server.py` 与 `models/pi0.py` 当前源码；**没有**把论文未开放的高层文本推理编造进开源调用路径。

```mermaid
sequenceDiagram
  autonumber
  participant Main as scripts/serve_policy.py main
  participant Config as policy_config.create_trained_policy
  participant Server as WebsocketPolicyServer._handler
  participant Robot as Robot Client
  participant Policy as policies/policy.py Policy.infer
  participant Model as models/pi0.py Pi0.sample_actions
  Main->>Config: create_policy(config, checkpoint)
  Config->>Config: load weights, norm stats, transforms
  Config-->>Main: Policy instance
  Main->>Server: WebsocketPolicyServer(policy).serve_forever()
  Robot->>Server: serialized observation and prompt
  Server->>Policy: infer(obs)
  Policy->>Policy: input transforms and normalization
  Policy->>Model: sample_actions(rng, observation)
  Model->>Model: prefix KV cache, denoise steps x10
  Model-->>Policy: action chunk
  Policy->>Policy: output transforms and unnormalize
  Policy-->>Server: actions and policy timing
  Server-->>Robot: actions and server timing
```

**源码核查：** [openpi 官方仓库归档](../../sources/repos/openpi.md)；该时序是已发布低层推理链路，不代表论文完整的高层语义推理与异构预训练。

## LeRobot 实现要点

- **入口与权重：** `policy.type=pi05`；基座 [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)，LIBERO 基座 `lerobot/pi05_libero_base`（见 `docs/source/pi05.mdx`）；依赖 `pip install -e ".[pi]"`；需接受 `google/paligemma-3b-pt-224` 分词器的 Hub 许可。
- **实现了什么：** 论文的「后训练」推理形态——PaliGemma（`gemma_2b`）+ `gemma_300m` action expert，flow matching，`num_inference_steps=10`，`chunk_size=n_action_steps=50`。state 在 `Pi05PrepareStateTokenizerProcessorStep` 中用 `np.digitize` 离散为 256 桶并写入提示词，与论文「本体状态离散化后作为文本 token 输入」一致；归一化默认 `QUANTILES`（状态与动作）。
- **没有实现什么（读源码+文档确认）：** ① 没有高层子任务自回归生成（`modeling_pi05.py` 里没有文本解码路径）；② 没有 FAST 离散动作预训练损失；③ MEM 长时程语言记忆未实现（`pi05.mdx` 的 Tip 明说只做短时视觉/本体记忆）。因此「π0.5 开放世界泛化」的分层推理效果不能直接用 LeRobot 的 `pi05` 复现，只能当作「π0.5 权重 + flow 动作头」使用。
- **LeRobot 扩展（非原论文）：** `use_visual_memory`/`use_proprioceptive_memory`（[MEM, arXiv:2603.03596](https://arxiv.org/abs/2603.03596) 的短时记忆，默认关）；`rtc_training_max_delay`（[训练期 RTC, arXiv:2512.05964](https://arxiv.org/abs/2512.05964)，默认 0）；`use_relative_actions`。这三项的论文本页未读，仅据 `docs/source/pi05.mdx` 转述。
- **知识隔离（knowledge insulation）：** `modeling_pi05.py` 的 `compute_layer_complete` 带 `knowledge_insulation` 开关（action query 看 detach 的 VLM KV），但 `PaliGemmaWithExpertModel.knowledge_insulation` 类属性默认 `False`，`PI05Config` 里没有对应配置项；真正启用它的是别的策略（如 `fineart_vla` 通过 `config.knowledge_insulation` 赋值）。详见 [Knowledge Insulation](./paper-knowledge-insulation.md)。
- **文档给出的复现数字（`docs/source/pi05.mdx`，LeRobot 在 LIBERO 微调 6k 步 vs OpenPI 参考）：** Spatial 97.0 / 98.8、Object 99.0 / 98.2、Goal 98.0 / 98.0、LIBERO-10 96.0 / 92.4，平均 97.5 / 96.85（单位 %，LeRobot / OpenPI；文档自述，本次未重跑）。

## 实验与评测读法

| 问题 | 原文实验与可复核结论 | 关键出处 |
|------|--------------------|----------|
| 是否真正跨场景 | 在训练未见的 **3 户真实家庭**及 mock home 执行厨房/卧室任务；展示 **10–15 分钟**长时操作，但不要把演示时长误读为统一成功率 | §V-A、Fig.6–7；官方博客 |
| 训练地点需要多少 | 训练家庭数从 **3 / 12 / 22 / 53 / 82 / 104** 增加，任务进度随之改善；104 地点下表现接近专门在测试家庭采样训练的对照，而非证明任意新家都稳定成功 | §V-B、Fig.8–9 |
| 异构机器人数据重要吗 | **no ME / no CE** 均显著恶化性能，同时移除两者更差；图 10 在 4 项任务上每策略每任务各测 **10 次** | §V-C、Fig.10 |
| 网页语义数据有什么用 | 在整体家务进度的图 10 中，去 WD 的差异**不显著**；在陌生对象语言跟随任务中，官网公布的 OOD Success Rate 为完整模型 **94%**、no WD **74%**、no CE **49%**、no ME **31%**；**这是特定对象操作指标，不是整屋清洁成功率** | §V-C、Fig.10–11；官方博客 Ablation |
| 显式高层推理是否必要 | 完整 π₀.₅ 最好；训练含 HL、部署省略显式高层步骤的 implicit HL 次之；去除 HL/VI/WD 的相应变体下降。VI 在高层移动操作样本中仅约 **11%**，但缺失会明显削弱结果 | §V-E、Fig.13、17 |
| 相比 π₀ 改进从何而来 | π₀.₅ 优于 π₀ 和 π₀-FAST+Flow；两阶段 FAST 预训加异构语义共训不能拆成“只是换了 flow head” | §V-D、Fig.12 |

**复现读法：** 论文的全量配方为 **280k 步 FAST 离散预训练 + 80k 步后训练**（后者 α=10），在推理时先自回归预测子任务，再通过动作专家生成 **50 步 / 1 秒**的连续动作块。公开 `openpi` 示例只是其中的 flow 动作头路径，不能直接代表论文完整系统。（原文 §IV、官方 README）

## 结论

**π₀.₅ 的关键不是单独增大 VLA，而是把跨本体操作、网页语义和高层任务标注转成可协同学习的监督，从而改善新家庭场景泛化。**

1. **先认准评测口径：** 论文展示的是未见家庭的家务任务能力；单项 OOD 对象指令跟随 94% 不代表整屋清洁成功率 94%。
2. **优先关注数据配比：** ME / CE 的缺失对操作性能影响显著，WD 对陌生物体理解和高层决策更关键，不能只看总体家务进度。
3. **分清训练与部署表示：** FAST token 主要用于高效率离散预训练；最终底层控制来自 flow-matching action expert 的连续动作。
4. **验证语义层的价值：** “implicit HL” 已能从子任务训练数据受益，显式语义规划还可以继续提高任务执行效果。
5. **复现前核对发布边界：** openpi 发布权重与 flow head 微调/推理代码，不等于论文的全量异构数据、文本高层决策与两阶段训练全部开放。

## 局限与风险

- **原文 §VI：** 对不熟悉的抽屉把手、难以开启的柜门仍会失败；机械臂遮挡污渍时存在部分可观测性困难；高层有时重复开关抽屉或被任务干扰。
- **上下文与任务约束：** 当前处理的用户指令相对简单，长期跨房间导航、记住物品放置位置等仍需要更强记忆和状态追踪。
- **控制安全：** 原论文移动平台以 **50 Hz** 输出目标姿态与底盘速度，用简单 PD 追踪，**没有额外轨迹规划或碰撞检测**；不宜把论文演示直接理解为具备独立安全保障的部署方案（§IV-E）。
- **开源边界（2026-11-10 核查）：** 官方博客不是代码仓库；[openpi](https://github.com/Physical-Intelligence/openpi) README 声明目前只支持 π₀.₅ 的 flow-matching head 训练和推理，未公开原始实验的全部异构数据。LeRobot 适配的可运行代码也不等于完整语义高层推理系统。
- **复现状态：** 本次复核了论文、项目页与官方源码入口，尚未在本仓库执行训练、推理 benchmark 或真实机器人实验。

## 与其他工作对比

| 维度 | 本工作（π0.5） | [π0](../methods/pi0-policy.md) | [π0.7](../methods/pi07-policy.md) | [基础策略](../concepts/foundation-policy.md) |
|------|----------------|------------------------------|----------------------------------|----------------------------------------------|
| 动作表示 | 预训 FAST 离散 + 后训连续 flow 专家 | 单一 flow-matching 连续动作 | 多模态提示 steer，异质数据对齐 | 通才/基础策略的抽象概念 |
| 目标场景 | 家庭移动操作长时任务、开放世界泛化 | 复杂操作的通用建模 | 组合任务 + 跨本体泛化 | 单一大模型覆盖多任务/本体 |
| 分层 | 先出语义子任务再高频 action chunk | 无显式两阶段分层 | 训练/推理提示 steer | — |
| 关系/取舍 | π0 的后继，加两阶段+分层；两种动作表示须对齐 | π0.5 的基座前身 | π 系更新代，蒸馏 RL 专精 | π 系均属其一种实现 |

## 关联页面

- [SLA：持续空间预训练与空间教师对齐（arXiv:2611.08373）](./paper-sla-spatial-language-action.md) — 在 π0.5 基座上持续预训练，需区分论文自适应门控与公开固定层配置

- [ActiveScale](./paper-activescale.md) — 在 π0.5 上加历史与位姿监督相机 token，联合学习视角及操作，不是此基座默认能力
- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [Knowledge Insulation（知识隔离）](./paper-knowledge-insulation.md) — 解释 π₀.₅ 异构 co-training 中 FAST 监督与连续动作专家的梯度隔离
- [π0-policy](../methods/pi0-policy.md)
- [pi07-policy](../methods/pi07-policy.md)
- [Robbyant（蚂蚁灵波）](./robbyant.md) — LingBot-VLA 1.0 / 2.0 与 LingBot-VA 论文均以 π₀.₅ 为对照基线
- [vla](../methods/vla.md)
- [Indi](./paper-indi.md) — 在 π0.5 与 GR00T-N1.7 上蒸馏行为意图（arXiv:2608.23478）
- [foundation-policy](../concepts/foundation-policy.md)
- [Emergent Transfer](./paper-emergent-transfer-cross-config.md) — 以 π₀.₅ 为骨干的跨配置遗留数据三相共训研究
- [RoboHarness](./paper-robo-harness.md) — 以 π₀.₅ 为异构策略库成员之一的长时程编排框架
- [ActFovea](./paper-actfovea.md) — 对冻结 π₀ 加运行时防护（π 系列部署侧对照）
- [WCM](./paper-wcm-world-critic-model.md) — 把 π₀.₅ 作为 flow matching 主干做 RL 后训练
- [CLIFT](./paper-clift-closed-loop-iterative-finetuning.md) — 以 π₀.₅ 作开放权重对照，同管线下明显落后于托管 API 的 GROD
- [G0.5](./paper-galaxea-g05.md) — VLM-as-Actor 开源对照；真机微调表直接打 π₀.₅
- [χ₀ / kai0](./paper-kai0.md) — 以 π₀.₅ 为唯一可跑通骨干做协同叠衣后训练；相对基线 SR 约 +250%
- [SPD](./paper-spd.md) — 灵巧真机：π0 风格单帧长 chunk 弱于历史+短 chunk（CoRL 2026）
- [FlashVLA](./paper-flashvla.md) — 在 \(\pi_{0.5}\) 上做流式异步动作解码（arXiv:2608.27384，已开源）
- [APXInf](./apxinf.md) — RLinf 生态端侧推理引擎；Thor FP8 将 OpenPI 端侧 ~278 ms 压至 ~26 ms 量级；LIBERO-10 92.2%
- [CLAP](./paper-clap-cross-embodiment.md) — 跨本体视频 WM 对 \(\pi_{0.5}\) 做推理时规划（arXiv:2608.27406，已开源）
- [GPT 6 Astra 具身策略评测](./paper-gpt-6-astra-embodied-policy.md) — RoboDojo 十任务上 π0.5 作「小脑」：混合 48% SR，仅 14.4% 步由 GPT 修正
- [RoboLab](./robolab.md) — RoboLab-120 Default 指令约 **28%** SR / **43.4** Score（Leaderboard 快照）

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [humanoid-motion-intelligence](../entities/humanoid-motion-intelligence.md)
- [robodojo](./robodojo.md)
- [paper-autohorizon](./paper-autohorizon.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [官方 π₀.₅ 项目页归档](../../sources/sites/pi05-open-world-generalization.md)
- [openpi 官方仓库归档](../../sources/repos/openpi.md)
- [LeRobot 仓库归档](../../sources/repos/lerobot.md)：固定提交 `9e5ee98…` 的 `policies/pi05/` 源码与 `docs/source/pi05.mdx`
- [Physical Intelligence 官方论文 PDF](https://www.pi.website/download/pi05.pdf)：2026-11-10 复核 §IV–VI 与原文图表；前次 §I–VI、附录通读记录见下方阅读归档
- [官方博客：π₀.₅](https://www.pi.website/blog/pi05)：2026-11-10 对照训练流程、开放世界评测及 OOD 消融图
- [pi05_reading_arxiv_2504_16054](../../sources/papers/pi05_reading_arxiv_2504_16054.md)：arXiv 全文通读归档
- [sources/papers/hmi_p059_pi05-open-world-vla.md](../../sources/papers/hmi_p059_pi05-open-world-vla.md)
- [SPD 论文归档](../../sources/papers/spd_corl_2026.md) — 灵巧真机上 π0 风格 chunk 对照
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)
- [sources/papers/chi0_kai0_arxiv_2602_09021.md](../../sources/papers/chi0_kai0_arxiv_2602_09021.md) — χ₀ 以 π₀.₅ 为生产向后训练基线

- [`sources/papers/rcl_awesome_wam_ref_a351afa5504418f3e26f_0-5-a-vision-language-action-model-with.md`](../../sources/papers/rcl_awesome_wam_ref_a351afa5504418f3e26f_0-5-a-vision-language-action-model-with.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://proceedings.mlr.press/v305/black25a.html>

- [flashvla_arxiv_2608_27384](../../sources/papers/flashvla_arxiv_2608_27384.md)

- [clap_arxiv_2608_27406](../../sources/papers/clap_arxiv_2608_27406.md)

## 推荐继续阅读

- [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)
- [Physical Intelligence π₀.₅ 项目页](https://www.pi.website/blog/pi05)
- [论文 PDF](https://www.pi.website/download/pi05.pdf)
- [Knowledge Insulation 技术说明](https://www.pi.website/research/knowledge_insulation)
- [代码](https://github.com/Physical-Intelligence/openpi)
- [HMI 逐篇解读 P059](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P059.md)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://proceedings.mlr.press/v305/black25a.html)
