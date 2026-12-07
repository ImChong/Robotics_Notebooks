---

type: entity
tags: [paper, vla, humanoid, multi-embodiment, flow-matching, behavior-cloning, reinforcement-learning, manipulation, bimanual, data-curation, sber-robotics, google]
status: complete
updated: 2026-12-07
arxiv: "2602.00919"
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
---

# Green-VLA：分阶段通才 VLA 与人形部署

**Green-VLA** 是 Sber Robotics Center 提出的 **分阶段 Vision–Language–Action 框架**（arXiv:[2602.00919](https://arxiv.org/abs/2602.00919)，[项目页](https://greenvla.github.io/)，[代码](https://github.com/greenvla/GreenVLA)）：在 **约 3000 小时** 跨本体机器人演示（少于 π₀ 的 >10k h）与 **24M** 网页多模态样本上，用 **DataQA 质量过滤**、**语义统一动作空间**、**五阶段课程** 与 **保守 R2 RL 对齐**，把单一 flow-matching 策略部署到 **Green 人形上身 32 DoF**、双臂 Cobot、WidowX 与 Google Robot，并在 Simpler / CALVIN / 电商货架等基准上报告 **R0 即超多项 foundation policy、R2 进一步拉开长程差距**。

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

## 方法

| 模块 | 作用 |
|------|------|
| **L0–L1** | 底座 VLM + **24M** 网页 VQA/指向/空间/多视角数据补物理与 affordance 先验 |
| **R0** | **>3000 h** 跨本体掩码 BC；**184M** 机器人域样本；64×H100 **>10⁵** 步 |
| **R1** | 目标本体高质量 SFT；SDPA、减 denoising 步等 **实时部署** 调优 |
| **R2** | **IQL** 轨迹优化 + **源噪声分布 RL**；不改 base flow 权重梯度 |
| **$\mathcal{A}_u$** | 64 维语义槽；$c_e$ 控制臂数/手型/关节或笛卡尔/移动底座等 |
| **DataQA** | 过滤低质段；DINOv3 视觉多样性；轨迹平滑与光流重采样 |
| **推理辅助** | Episode progress、GMM **OOD**、**JPM + ΠGDM** 精确抓取点 |
| **任务规划** | 冻结 **GigaVision** 分解子任务、episode-end 与 VLM 反馈重规划 |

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

| 设置 | 要点 |
|------|------|
| 规模 | 约 **5B**（Qwen3-VL-4B + action expert）；早期 PaliGemma 3B 约 **4B** |
| ALOHA 清理桌 R0 | First-item SR **69.5%**；均时 **1m35s**（π₀ 35.6% / 2m59s） |
| Simpler WidowX | R0→R1→R2 递进；R2 avg success **79.1%**（+24% vs R1） |
| Simpler Google Robot | Qwen3-VL R1 平均 **71.8%** |
| CALVIN ABC→D | R2 显著提升 **ACL** 与组合泛化 |
| 电商货架 | JPM 在 **SKU 级** 与 **OOD 包装** 上大幅提升 |
| Green 人形 | pick/place/handover/水果分拣/清理；**OOD 布局** 仍任务跟随 |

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
