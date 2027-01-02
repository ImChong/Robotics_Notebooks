---

type: entity
tags: [paper, vla, humanoid, multi-embodiment, flow-matching, behavior-cloning, reinforcement-learning, manipulation, bimanual, data-curation, sber-robotics, google]
status: complete
updated: 2027-01-02
arxiv: "2602.00919"
code: "https://github.com/greenvla/GreenVLA"
original:
  - ../../sources/papers/greenvla_arxiv_2602_00919.md
related:
  - ../methods/vla.md
  - ../methods/behavior-cloning.md
  - ../methods/diffusion-policy.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
  - ../concepts/foundation-policy.md
  - ../formalizations/foundation-policy-alignment.md
  - ./xiaomi-robotics-0.md
  - ./qwen-vla.md
  - ./paper-rove-humanoid-vla-intervention.md
  - ./paper-legs-embodied-gaussian-splatting-vla.md
  - ./paper-green-for-go-vla-nav-grounding.md
sources:
  - ../../sources/papers/greenvla_arxiv_2602_00919.md
  - ../../sources/repos/greenvla.md
  - ../../sources/sites/greenvla-github-io.md
summary: "Green-VLA（arXiv:2602.00919，Sber Robotics Center）五阶段 VLA：L0 底座 VLM→L1 网页接地→R0 多本体预训练→R1 本体 SFT→R2 保守 RL；DataQA+64 维语义统一动作+flow-matching 专家；Green 人形 32 DoF 上身零样本跨本体部署，R0 即超 π₀ 等基线，R2 在 WidowX 上较 R1 +24% 绝对成功率。"
authors:
  - "I. Apanasevich"
  - "M. Artemyev"
  - "R. Babakyan"
  - "P. Fedotova"
  - "D. Grankin"
  - "E. Kupryashin"
  - "A. Misailidi"
  - "D. Nerus"
  - "A. Nutalapati"
  - "G. Sidorov"
  - "I. Efremov"
  - "M. Gerasyov"
  - "D. Pikurov"
  - "Y. Senchenko"
  - "S. Davidenko"
  - "D. Kulikov"
  - "M. Sultankin"
  - "K. Askarbek"
  - "O. Shamanin"
  - "D. Statovoy"
  - "E. Zalyaev"
  - "I. Zorin"
  - "A. Letkin"
  - "E. Rusakov"
  - "A. Silchenko"
  - "V. Vorobyov"
  - "S. Sobolnikov"
  - "A. Postnikov"
---

# Green-VLA：分阶段通才 VLA 与人形部署

**Green-VLA** 是 Sber Robotics Center 提出的 **分阶段 Vision–Language–Action 框架**（arXiv:[2602.00919](https://arxiv.org/abs/2602.00919)，[项目页](https://greenvla.github.io/)，[代码](https://github.com/greenvla/GreenVLA)）：在 **约 3000 小时** 跨本体机器人演示（少于 π₀ 的 >10k h）与 **24M** 网页多模态样本上，用 **DataQA 质量过滤**、**语义统一动作空间**、**五阶段课程** 与 **保守 R2 RL 对齐**，把单一 flow-matching 策略部署到 **Green 人形上身 32 DoF**、双臂 Cobot、WidowX 与 Google Robot，并在 Simpler / CALVIN / 电商货架等基准上报告 **R0 即超多项 foundation policy、R2 进一步拉开长程差距**。

> 署名核对（2027-01-02）：[arXiv:2602.00919v2 作者元数据](https://arxiv.org/abs/2602.00919v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**先让网页多模态教会 VLM「世界长什么样」，再用质量对齐的统一动作把异构机器人焊成一套 flow 策略，最后用不直接穿 flow 梯度的 RL 把 BC 饱和的长程灵巧任务推过最后一英里。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作统一的多模态策略模型 |
| VLM | Vision-Language Model | 预训练视觉–语言底座；Green-VLA 用 Qwen3-VL-4B 等 |
| BC | Behavior Cloning | 监督模仿；R0–R1 主训练范式，长程易饱和 |
| RL | Reinforcement Learning | R2 阶段用 IQL 轨迹优化与源噪声分布对齐 |
| JPM | Joint Prediction Module | 语言条件 2D 指向 → 3D/IK 目标，再 ΠGDM 引导 flow |
| OOD | Out-of-Distribution | GMM 状态密度检测并沿密度梯度修正动作 |
| ACL | Average Chain Length | 长程任务中 primitive 动作链平均长度 |
| SR | Success Rate | 任务成功率 |
| DoF | Degrees of Freedom | Green 人形上身 32 维关节控制 |
| IQL | Implicit Q-Learning | R2 轨迹优化所用的离线 Q 学习 |

## 为什么重要

- **「堆数据」之外的配方：** 论文明确论证 **分阶段**（L1 语义 → R0 affordance → R1 本体 → R2 奖励）比单阶段 BC 更能兼顾 **泛化、效率与真机可靠**；与 π₀.₅、EO-1、WALL-OSS 等「网页+机器人」叙事对齐但给出 **可操作的五段标签**。
- **统一动作不是 padding：** $\mathcal{A}_u \subset \mathbb{R}^{64}$ **固定语义槽** + **embodiment prompt** + **掩码损失**，避免跨数据集 **虚假坐标惩罚**；并含 **retargeting** 把人形外数据当「类人意图」吃进 Green 人形。
- **质量与节奏同等重要：** DataQA（抖动/清晰度/多样性/方差）+ **光流速度对齐** + **$\alpha_t$ 采样课程**，在 **<π₀ 数据量** 下 R0 清理桌 **First-item SR 69.5%**（π₀ 35.6%）。
- **flow-VLA 的 RL 落地：** R2 不直接对 flow 做 PPO/GRPO，而用 **Q 梯度轨迹修正回灌** 与 **初始噪声 actor**——对 [VLA](../methods/vla.md) 后训练选型是具体参照。
- **人形上身真机闭环：** 同一 checkpoint 覆盖单臂到 **32 DoF 双手灵巧**；配合冻结 **GigaVision** 任务规划器，展示 **慢规划 + 快 VLA** 的可部署分层。

## 核心原理

Green-VLA 将通用操作策略拆解为 **「数据清洗与对齐 + 语义统一动作空间 + 五阶段渐进课程 + 推理引导/安全 + 保守 RL 后训练」** 五层协同体系（[arXiv:2602.00919v2](https://arxiv.org/html/2602.00919)）：

| 模块 | 核心机制与关键公式/参数 |
|------|------|
| **L0–L1（语义与物理先验）** | 基于现成 VLM（**Qwen3-VL-4B-Instruct**，总参数 ~5B；早期 **PaliGemma 3B** ~4B）在 **24M** 非机器人网页多模态样本（RefSpatial、AgiBot VQA/像素轨迹、RoboPoint、ShareRobot、Robo2VLM、PixMo-Points、MS COCO、A-OKVQA、OpenSpaces、Sun RGB-D 2D 子集）上学习空间指代、2D 点指认与物理 affordance。 |
| **R0（多本体预训练）** | 在 **184M** 机器人样本（**>3000 h**，含 AgiBotWorld、DROID、Galaxea、ActionNet、Fractal、Bridge、RDT、BiPlay、RoboMind 人形子集及自采 Green Humanoid 48h/ALOHA any_pick 11.2h）上于 **64×H100** 训练 **>10⁵** 步；对 Green 人形采用 **左右对称镜像翻转** 与 **仅限物理可逆任务（pick/handover 等）的时间反转** 将 48h 扩至 **167h**。 |
| **R1（目标本体 SFT）** | 使用目标本体高质量子集微调，配合 SDPA 注意力、轻量头与减少去噪步数满足实时控制；R0/R1 以速度因子 $v$ 对动作专家隐藏状态做 RMSNorm 调制：$\hat{h}_t = \gamma(v)\,\mathrm{RMSNorm}(h_t) + \beta(v)$，推理时可调节精度与长程速度权衡。 |
| **R2（保守 RL 对齐）** | 两条不直接将 RL 梯度回传穿过 flow 模型的路线：① **IQL 轨迹优化 + 重微调**：训练离线 critic $(L_V, L_Q)$，沿归一化动作梯度 $a \leftarrow a + \eta \frac{\nabla_a Q(s,a)}{\|\nabla_a Q(s,a)\|}$ 迭代 $N$ 步，**经环境重放验证有效后才回灌数据**，再从 R0 权重重启 R1 式 SFT；② **源分布优化**：在线训练小 actor $\pi_{\theta_{\text{noise}}}(\epsilon\|s)$ 学习 flow 初始噪声分布 $p_0'$，使生成轨迹留在 BC 流形附近安全探索。 |
| **$\mathcal{A}_u$（统一动作空间）** | 固定 **64 维语义槽** $\mathcal{A}_u \subset \mathbb{R}^{64}$，通过映射 $\Phi_e: \mathcal{A}_e \to \mathcal{A}_u$ 与二值掩码 $m_e \in \{0,1\}^{64}$ 对齐各本体，掩码 BC 损失 $\mathcal{L}_{\text{uni}} = \mathbb{E}[\|m_e \odot (\pi_\theta(x_t^e,c_e) - \Phi_e(a_t^e))\|_2^2]$ 消除 padding 在 $(1-m_e)$ 上产生的虚假梯度；同时将源噪声局部化为 $\tilde{\epsilon} = m_e \odot \text{embed}(\epsilon_e)$，并输入结构化控制提示 $c_e = (\text{\#arms}, \text{\#hands}, \text{gripper/dex-hand}, \text{joint/cartesian}, \text{mobile/static}, \text{slots used})$ 与运动学 retargeting。 |
| **DataQA 与采样课程** | 过滤缺失帧/异常时长/夹爪模式错误（如 pick-place 须满足 open-closed-open），用抖动 $S_{\text{tremble}}$、拉普拉斯清晰度 $S_{\text{sharp}} = \text{median}(\text{MaxPool}(\text{std}_{\text{block}}(\nabla^2 I)))$、DINOv3 视觉多样性 $D_{\text{vis}}$ 与状态协方差迹 $D_{\text{state}}=\sqrt{\text{tr}(\text{Cov}(s))}$ 评估并赋权；腕部光流幅度估计速度后做 **单调三次样条重采样**；混合采样权重随 $W_i^{(t)} \propto w_i^{\alpha_t}$（$\alpha_0=0 \to \alpha_T=1$）退火，防高动量优化器（$\beta_1=0.95\text{--}0.98$）早期坍缩至单一大数据集。 |
| **推理辅助与规划** | 预测归一化进度 $\hat{\rho}_t \in [0,1]$（$>0.98$ 触发高层核验）；用训练集状态 **GMM OOD 检测**，当 $p_{\text{train}}(s) < \tau_{\text{ood}}$ 时沿 $s + \alpha\nabla p_{\text{train}}(s)$（$\alpha=0.2$）修正；**JPM + ΠGDM**：VLM 指向 2D $(u,v)$ → 深度反投影 $p^\star = T_c^w [d(u,v)K^{-1}[u,v,1]^\top, 1]^\top$ → IK 求 $q^\star$ → 免训练伪逆引导流场；顶层挂载冻结 **GigaVision**（基于 GigaChat）将语言分解为原子子任务并闭环重规划。 |

### 流程总览

```mermaid
flowchart TB
  subgraph data [数据与质量]
    web["L1 · 24M 网页多模态"]
    rob["R0 · >3000h 跨本体演示"]
    qa["DataQA 过滤 + 光流对齐"]
    unify["语义统一 𝒜_u + retargeting"]
    web --> qa
    rob --> qa --> unify
  end
  subgraph train [五阶段训练]
    l0["L0 底座 VLM"]
    l1["L1 网页接地"]
    r0["R0 多本体预训练"]
    r1["R1 本体 SFT"]
    r2["R2 RL 对齐\nIQL 轨迹优化 + 噪声 actor"]
    l0 --> l1 --> r0 --> r1 --> r2
  end
  subgraph infer [部署推理]
    plan["GigaVision 任务规划\n子任务 + 反馈"]
    vla["Green-VLA\nflow-matching 动作专家"]
    aux["JPM 引导 · OOD · episode-end"]
    green["Green 人形 32DoF 上身\n及 Cobot / WidowX 等"]
    plan --> vla
    aux --> vla --> green
  end
  unify --> r0
  r2 --> infer
```

## 实验要点（归纳）

| 设置 | 关键量化结果与论文核对结论 |
|------|------|
| 模型规模与预训练 | 主配置约 **5B**（**Qwen3-VL-4B-Instruct** + action expert；早期 **PaliGemma 3B** 约 4B）；R0 在 **64×H100** 上训练 **>10⁵** 步（约 3000 h 统一机器人数据 vs π₀ >10k h） |
| ALOHA Cobot Magic 清理桌（R0 零微调，Table 2） | First-item SR **69.5%**、平均清理 **1m35s**（Tape 83.1 / Screwdrivers 52.1 / Pliers 63.7）；显著优于 π₀（**35.6% / 2m59s**）、AgiBot GO-1（**38.4% / 3m57s**）、GR00T N1（**33.2% / >5m**）与 WALL-OSS（**12.1% / >5m**） |
| SimplerEnv Google Robot（Table 3） | PaliGemma 3B 递进：R0 **45.1%** → R1 **48.1%** → R2 **57.3%**（VM 52.4 / VA 62.3）；**Qwen3-VL-4B R1** 平均 **71.8%**（VM **77.0%** / VA **66.7%**），高于 π₀（42.6%）、π₀.₅（53.6%）、GR00T-N1.6（60.5%）、X-VLA（63.8%）、EO-1（69.8%）；依赖 EEP 终止头防到达后无效晃动 |
| SimplerEnv WidowX Bridge（Table 4） | PaliGemma 3B 递进：R0 **45.0%** → R1 **55.2%** → R2 **79.1%**（**+24%** 绝对成功率，Pick Grasp 91.7%）；**Qwen3-VL-4B** 从 R1 **72.9%**（Grasp 89.6%）→ **R2 80.5%**（Grasp **94.6%**，Spoon 80.2 / Cubes 70.8 / Eggplant 94.8 / Carrot 76.1） |
| CALVIN ABC→D（§5.2 / Fig. 14b） | R1 与微调 π₀ 持平，R2 显著提升 **ACL** 与组合长程任务（官方仓库公布 R2 stride-4 checkpoint **ACL = 4.57**）；论文注明 CALVIN 评测**未启用统一动作空间** |
| 电商货架 JPM + R2（§5.1–5.2） | JPM 在 ID-Coarse、**ID-SKU（精确口味/规格）** 与 **OOD 新包装** 上大幅提升 top-1（Fig. 11）；R2 针对饼干、洗发水、柔性宠物粮袋等难抓物提升接触几何与成功率（Fig. 14a） |
| Green 人形真机（§5.1, Fig. 12–13） | 覆盖 32 DoF 上身控制（含左/右手抓放、篮中取物、臂间交接、递送给用户、水果分拣、ACL≤4 复合链与清理桌用时），在 **OOD 场景布局** 下仍保持精确手部指定与指令跟随 |

## 源码运行时序图

微调入口：`accelerate launch --num_processes=8 --config_file <accelerate_config> lerobot/scripts/train_with_validation.py --config-name=finetune_greenvla_bridge`（需先 `accelerate launch lerobot/scripts/compute_dataset_stats.py --data-config <name> --assets-dir <dir>` 生成归一化统计）。

```mermaid
sequenceDiagram
    autonumber
    participant U as accelerate launch
    participant T as train_with_validation.py
    participant D as train_utils 与 create_dataloader
    participant P as GreenVLAPolicy
    participant M as GreenVLAPolicyModel
    participant O as update_policy
    U->>T: 启动 hydra_train 并读取 finetune_greenvla_bridge.yaml
    T->>D: instantiate_data_config 构建 robotics_dataset 工厂
    T->>D: create_train_val_datasets_distributed 或 create_lerobot_dataset_by_config
    D-->>T: 数据集与 norm_stats
    T->>P: hydra instantiate 策略并 load_safetensors_weights 载入 pretrained_path
    loop 每个 micro step
        T->>T: next dl_iter 取批次并 torch_preprocess_dict 做图像增强
        T->>O: update_policy 传入 batch
        O->>P: policy batch 即 forward
        P->>M: forward_flow_matching 前缀 KV 缓存加动作专家去噪损失
        M-->>O: loss
        O->>O: accelerator.backward 梯度裁剪 optimizer.step
    end
    opt 每 val_freq 步
        T->>D: evaluate_policy 计算 val_loss 与 val_action_mse
    end
    T->>T: save_checkpoint 并 update_last_checkpoint
```

推理路径（`examples/example_inference_bridge.py`）：`load_pretrained_policy(model, data_config_name="bridge")` 返回 `policy, input_transforms, output_transforms` → `input_transforms(raw_obs)` → `torch_preprocess_dict_inference` / `move_dict_to_batch_for_inference` → `policy.select_action(batch)`（flow_matching 模式下进入 `sample_actions`：`encode_vlm_prefix_with_kv_cache` 后在 `denoise_step` 上从 t=1 积分到 0）→ `output_transforms` 反归一化并把增量转绝对动作。示例使用随机构造的假观测，不连接真机或仿真器。

图依据：`greenvla/GreenVLA@2a2439c`（2026-12-07 核对），通读了 README、`docs/FINE_TUNING.md`、`docs/INFERENCE.md`、`lerobot/scripts/train_with_validation.py`、`lerobot/common/utils/train_utils.py` 的 `update_policy` / 数据构建部分、`policies/factory.py`、`modeling_greenvla_policy.py` 与 `finetune_greenvla_bridge.yaml`。未下载权重、未运行；仓库内未检索到 DataQA、IQL（R2）、JPM、GigaVision 的实现（仅发布 R1/R2 checkpoint 与 BC/flow 微调与推理代码），故图中不含这些模块。

## 工程实践

- **开源边界（部分开源，截至 `greenvla/GreenVLA@2a2439c`）：**
  - **已开源**：2B/5B Base（`stride-1` 与 `stride-4`）及 Bridge / Fractal / CALVIN 的 R1/R2 权重（Hugging Face `SberRoboticsCenter/greenvla`），以及基于 LeRobot/OpenPI/StarVLA 改写的 **BC/flow-matching 微调与推理管线**。
  - **未开源**：DataQA 清洗与光流对齐脚本、L1/R0 大规模预训练管线、R2 IQL/噪声 actor 训练代码、JPM+ΠGDM 与 GigaVision 规划器实现，以及 Green 人形专有数据与硬件部署栈。
- **架构变体与硬件开销选型（仓库实测）：**
  - `stride-1`（action expert 层数 = VLM 36 层）：推理显存 **~12.5 GB**，80 GB GPU（3×448²、`tokenizer_max_length=640`）训练 `batch_size=5`；4B 代理前向耗时 **0.273 s**（`torch.compile` 后 **0.181 s**），适合高容量微调与 Bridge/CALVIN。
  - `stride-4`（`expert_block_stride: 4`，动作专家层数减至 1/4）：推理显存 **~11.1 GB**，训练 `batch_size=6`，前向耗时 **0.124 s**（编译后 **0.098 s**），适合低延迟部署与 Fractal R1。
- **微调落地关键配置（`lerobot/conf/policy/greenvla_policy.yaml` & `finetune_greenvla_bridge.yaml`）：**
  - **前置统计与数据组织**：必须先用 `compute_dataset_stats.py --max-samples 400000` 生成 `norm_stats`；R1 微调推荐使用 `normalization_mode: mean_std`（基础默认 `quantile`），优先采用 `mixture/<dataset>` 配置以在多进程间切分数据。
  - **接口与动作参数**：开源实现中 `max_state_dim: 48`、`max_action_dim: 48`（论文统一空间为 64 维概念槽，代码默认配置 48 维），三视角固定 `[base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb]`（`image_shape: [448, 448]`）；`n_action_steps: 10`、`num_steps: 10`，并开启 `mask_padded_actions: true`、`add_control_mode: true`、`add_embodiment_name: true`。
  - **训练稳定性与注意力后端**：配置明确要求 `attention_implementation: sdpa`（**`flash_attention_2` 不支持 `flow_matching` / `mixed` 模式**）；采用 `suffix_attention_mask: block`、`action_head_batch_multiplier: 4`、状态噪声 `state_noise_amplitude: 0.1`、可学习层组合 `enable_learnable_layer_combination: true`（`identity` 初始化）；Bridge 微调采用 AdamW（`lr: 1e-4`, `betas: [0.9, 0.95]`, `grad_clip_norm: 1.0`）配 WSD 调度器（1000 warmup / 34000 stable / 15000 decay）。
- **推理与 SimplerEnv 复现注意事项（`docs/INFERENCE.md`）：**
  - 使用 `load_pretrained_policy(model_or_path, data_config_name="bridge")` 自动载入权重、前后处理变换与归一化统计；SimplerEnv Bridge (WidowX) 评测使用 `action_horizon=2`。
  - 官方提示 Bridge 基准不同轮次间存在最高 **±6%** 的波动，对比实验需多次评测取均值。

## 结论

**Green-VLA 的主张是「配方比数据量更重要」：在刻意少于 π₀ 的机器人数据上，用质量过滤、语义统一动作与五阶段课程换取跨本体泛化，最后用不直接穿 flow 梯度的保守 RL 补 BC 在长程任务上的饱和。**

- 真正起作用的三件事是 **DataQA 质量过滤 + 光流速度对齐**、**64 维语义槽统一动作空间（掩码而非 padding）**、**L0–L1–R0–R1–R2 分阶段课程**；证据是约 3000 h 数据下 R0 清理桌 First-item SR 69.5% vs π₀ 35.6%。
- **R2 是取舍而非局限**：用 IQL 轨迹优化与初始噪声 actor 回灌，代价是探索被限制在 BC 流形附近，收益是稳定性——Simpler WidowX 上 R2 较 R1 +24% 绝对成功率。
- 人形侧的价值在 **同一 checkpoint 覆盖单臂到 32 DoF 双手灵巧**，并以冻结 GigaVision 做「慢规划 + 快 VLA」分层；但该规划器推理时冻结，规划能力不随部署迭代。
- 主要风险在上游：跨本体收益依赖 **retargeting 保真度** 与数据中灵巧技能的覆盖；CALVIN 评测未使用统一动作空间（论文自注），跨基准结论不宜整体外推。
- 与 [ROVE](./paper-rove-humanoid-vla-intervention.md) 对照：后者靠部署后干预 RL 补最后一英里，Green-VLA 走离线轨迹修正；与 π₀ 系的差别不在动作头（同为 flow），而在阶段划分与动作空间构造。

## 常见误区或局限

- **误区：「Green-VLA = 又一个 π₀ 换皮」。** 差异在 **显式五阶段**、**DataQA+统一动作课程**、**不直接 RL 穿 flow** 与 **Green 人形 32 DoF 部署**；数据量 **刻意少于 π₀** 仍 R0 领先部分基线。
- **误区：「统一动作 = 零填充向量」。** 论文用形式化说明 padding 的 **虚假梯度项**；Green-VLA 用 **掩码 + 语义槽 + control prompt** 解决。
- **误区：「R2 = 在线 PPO 微调 VLA」。** R2 主要是 **离线轨迹修正回灌** 与 **噪声分布 actor**，保持 BC 流形附近探索。
- **局限：** 性能仍依赖 **retargeting 保真度** 与数据 **灵巧技能覆盖**；高层 GigaVision **推理时冻结**，多语言与在线安全 RL 列为未来工作；CALVIN 评测 **未用统一动作空间**（论文注明）。

## 与其他工作对比

| 维度 | Green-VLA | π₀ / π₀.₅ | GR00T N1 | EO-1 | ROVE |
|------|-----------|-----------|----------|------|------|
| 阶段标签 | **L0–L1–R0–R1–R2** | 网页+机器人预训练+微调 | 人形 foundation + 微调 | 交错 VTA 预训练 | 部署后 **干预 RL** |
| 动作头 | **Flow matching** | Flow | Flow / diffusion 族 | 自回归+动作 | 预训练 VLA + OVE |
| 跨本体 | **$\mathcal{A}_u$ + prompt** | 统一但叙事不同 | 人形为主 | 通用 | 人形 IRON |
| RL 后训练 | **IQL 轨迹 + 噪声 actor** | RECAP / π\* 等 | — | — | **MoCap 干预** |
| 人形重点 | **Green 32 DoF 上身** | 多平台 | NVIDIA 人形栈 | 通用 | XPENG 人形 |

## 关联页面

- [VLA](../methods/vla.md) — foundation policy 总览与后训练路线
- [Manipulation](../tasks/manipulation.md) — 操作任务与 VLA 分层
- [Behavior Cloning](../methods/behavior-cloning.md) — R0–R1 主范式与饱和问题
- [Foundation Policy Alignment](../formalizations/foundation-policy-alignment.md) — 跨本体动作对齐形式化
- [Xiaomi-Robotics-0](./xiaomi-robotics-0.md) — 同 **Qwen3-VL + DiT flow** 族的工程对照
- [Qwen-VLA](./qwen-vla.md) — Qwen3-VL 系通才 VLA
- [ROVE](./paper-rove-humanoid-vla-intervention.md) — 人形 VLA **部署经验** 后训练另一路径
- [LEGS](./paper-legs-embodied-gaussian-splatting-vla.md) — 人形操作 **合成数据 + VLA 微调** 对照
- [JoyAI-RA 0.5](./paper-joyai-ra-05.md) — 另一套统一动作（130-D）+ 内–外环 RL 的 VLWA 配方（未开源）
- [Green for Go](./paper-green-for-go-vla-nav-grounding.md) — **同名易混**：UCL 导航 VLA 的绿/红可通行 overlay，不是本页分阶段通才模型
- [Temporal GRPO](./paper-temporal-grpo.md) — 对照：rollout 内阶段信用，不是 L0–R2 训练课（arXiv:2608.13026）

## 参考来源

- [Green-VLA 论文摘录（arXiv:2602.00919）](../../sources/papers/greenvla_arxiv_2602_00919.md)
- [GreenVLA 代码归档](../../sources/repos/greenvla.md)
- [Green-VLA 项目页归档](../../sources/sites/greenvla-github-io.md)

## 推荐继续阅读

- 论文 HTML：<https://arxiv.org/html/2602.00919>
- 论文 PDF：<https://arxiv.org/pdf/2602.00919>
- 项目页：<https://greenvla.github.io/>
- 代码：<https://github.com/greenvla/GreenVLA>
- Black et al., *π₀: A Vision-Language-Action Flow Model for General Robot Control*
- Bjorck et al., *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots*
- Qu et al., *EO-1: Interleaved Vision-Text-Action Pretraining for General Robot Control*
