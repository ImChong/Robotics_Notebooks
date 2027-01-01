---
type: entity
authors:
  - "Tony Z. Zhao"
  - "Vikash Kumar"
  - "Sergey Levine"
  - "Chelsea Finn"
institutions: [stanford, meta, berkeley]
tags:
  - paper
  - imitation-learning
  - action-chunking
  - bimanual
  - teleoperation
  - stanford
status: complete
original:
  - ../../sources/papers/act_arxiv_2304_13705.md
  - ../../sources/repos/act-aloha.md
updated: 2027-01-02
arxiv: "2304.13705"
code: https://github.com/tonyzhaozh/act
related:
  - ../methods/action-chunking.md
  - ../concepts/receding-horizon-policy-execution.md
  - ./paper-diffusion-policy.md
  - ./paper-why-action-chunking-improves-bc.md
  - ../overview/vla-wm-reading-roadmap-14-papers-technology-map.md
  - ./lerobot.md
  - ../overview/embodied-algorithm-stack-2026-vla-diffusion-rl-world-model.md
sources:
  - ../../sources/papers/act_arxiv_2304_13705.md
  - ../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md
  - ../../sources/repos/act-aloha.md
  - ../../sources/repos/lerobot.md
  - ../../sources/blogs/wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md
summary: "ACT（arXiv:2304.13705，Stanford）：CVAE + Transformer 预测动作 chunk；低成本 ALOHA 双手精细操作。tonyzhaozh/act 已开源。"
---

# ACT：低成本硬件上的动作块 Transformer

**ACT**（*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*，[arXiv:2304.13705](https://arxiv.org/abs/2304.13705)，[代码](https://github.com/tonyzhaozh/act)）由 **Stanford、UC Berkeley、Meta** 作者共同提出：用 **CVAE + Transformer** 一次预测未来 **K** 步动作，在整套成本 **低于 $20k** 的 ALOHA 双臂上做精细操作。机制页见 [action-chunking](../methods/action-chunking.md)。

> 署名核对：[arXiv:2304.13705v1 论文首页](https://arxiv.org/pdf/2304.13705v1)（2027-01-02）。首页四作者、三署名机构，保留原始拼写。

## 一句话定义

**一次输出一短段动作，用时间集成抹平抖动，让低频策略驱动高频双手。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ACT | Action Chunking with Transformers | 本方法 |
| CVAE | Conditional Variational Autoencoder | 多样化 chunk 生成 |
| ALOHA | 低成本双臂遥操作平台 | 论文配套硬件 |
| TE | Temporal Ensemble | 重叠 chunk 平均 |

## 为什么重要

- 纳入 [VLA/WM 阅读路线](../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md) 的动手入门。
- Action chunking 后来成为 VLA 标配，机制解释见 [why action chunking](./paper-why-action-chunking-improves-bc.md)。
- 证明低成本遥操作 + 简单算法也能做精细双手。
- **已开源** `tonyzhaozh/act`。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | Stanford、UC Berkeley、Meta |
| **硬件** | ALOHA 低成本双臂 |
| **结构** | 多视角视觉编码 + CVAE + Transformer 解码 |
| **控制** | chunk 预测 + 时间集成 |
| **开源** | **已开源** [tonyzhaozh/act](https://github.com/tonyzhaozh/act) |

## 核心原理

训练时，CVAE 编码器结合专家动作块与当前关节状态估计潜变量；视觉编码器处理多视角图像，Transformer 在关节状态与潜变量条件下预测未来一段动作。推理时将潜变量设为零，针对同一执行时刻的重叠预测进行指数加权时间集成（Temporal Ensembling）。这一机制与 Diffusion Policy 的滚动重规划不同。

### 流程总览

```mermaid
flowchart LR
  cam[多视角图像] --> enc[视觉编码]
  q[关节状态] --> cvae[CVAE 编码器]
  enc --> dec[Transformer 解码]
  cvae --> dec
  dec --> chunk[K 步动作]
  chunk --> te[时间集成]
  te --> arms[双手执行]
```

## 工程实践

原论文的 ALOHA 使用四个相机和两条随动臂，训练时记录 50 Hz 遥操作数据；ACT 学习未来动作块，推理用 z=0 并在同一控制时刻重叠多个 chunk 做指数加权平均。不要把 temporal ensembling 简化为固定 5 Hz 推理，也不要将图 1 的整套硬件成本误写为 $2k。

### 原版训练和真机部署接口
论文附录 B/C：四路 RGB 图像为 480×640、30 fps，相机时间采样和 50 Hz 动作时钟不可等同；14 维关节位置和 14 维动作均为两臂各六关节加夹爪。附录 D Table III 配方：学习率 1e-5、batch 8、编码层 4、配置解码层 7、hidden 512、FF 3200、8 heads、K=100、KL 权重 10（源码取 Transformer 返回值的第一个输出，须按实际版本核对）。输入专家动作带 padding mask，L1 按有效位置掩码（论文 Algorithm 1 伪代码写 MSE，但 §IV-C 及公开代码明确为 L1）；推理使用先验均值零向量而非随机采样。50 Hz 下 K=100 对应 2 秒预测窗口，并不意味着必需开环执行 2 秒。
[ALOHA 官方项目页](https://tonyzhaozh.github.io/aloha/) 保留于独立硬件实体；其硬件仓库有 `aloha_scripts/real_env.py`、`record_episodes.py`、`constants.py`，`DT=0.02`，四路相机名 high/low/left_wrist/right_wrist；原版环境依赖 ROS1，不能默认假设 ROS2 Humble。真机首次运行前检查驱动、标定、关节/夹爪尺度及保护逻辑。

论文 §V-B 的真机数据为绝大多数任务 50 条、Thread Velcro 100 条，每条 8–14 s；10–20 min 是累计有效示范，不含复位与失败采集，实际人工采集约 30–60 min。§IV-C 报告每任务约 80M 参数、RTX 2080 Ti 约 5 小时训练、约 10 ms 单次推理，均非当前硬件实测。

## 评测

- 原论文包含两项模拟任务、六项 ALOHA 真机任务；Table I 模拟最终成功率：scripted / human 数据 Transfer Cube 86% / 50%、Insertion 32% / 20%；真机 Slide Ziploc、Slot Battery 最终成功率分别 88%、96%。Table II 还给出 Open Cup 84%、Thread Velcro 20%、Prep Tape 64%、Put On Shoe 92%（每个真机任务 25 次、一个训练 seed；为末列阶段指标）；各子阶段分数不可混为最终成功率。
- 精细双臂任务上相对逐步 BC 更稳。
- chunk 长度与时间集成是主超参。
- 表以 [原文](https://arxiv.org/abs/2304.13705) 为准。

## 结论

**入门模仿学习优先 ACT + ALOHA 路线：先跑通 chunk，再换扩散或 VLA 头。**

- 不采用 TE 时策略查询频率可与控制频率解耦；原版 TE 每个控制步查询策略
- 双手必须联合建模，不要两只胳膊各训一个策略
- 时间集成减抖，但 **TE ≠ Diffusion Policy 式 receding horizon**（见 [滚动预测执行](../concepts/receding-horizon-policy-execution.md)）
- 后续 VLA 的 chunk 多从此处工程化
- 机制深挖读 [action-chunking](../methods/action-chunking.md)

## 源码运行时序图

原版函数级链对照 [imitate_episodes.py](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/imitate_episodes.py)、[policy.py](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/policy.py)、[detr_vae.py](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/detr/models/detr_vae.py) 及独立 [ALOHA ROS1 真机仓库](https://github.com/tonyzhaozh/aloha/tree/06369f03cd8e0a47e16d3a90167853fd33af7557)。未进行硬件运行。

```mermaid
sequenceDiagram
    autonumber
    actor CLI as imitate_episodes
    participant ACT as ACTPolicy / DETRVAE
    participant Env as ALOHA RealEnv
    CLI->>ACT: train_bc 传入 qpos、图像、动作块和 padding
    ACT->>ACT: CVAE posterior 采样 + masked L1 + beta KL
    CLI->>ACT: eval_bc 加载 checkpoint 及 dataset_stats
    loop 每控制步（DT=0.02）
        Env-->>CLI: qpos + 四路相机观测
        opt 到达 query_frequency 或 temporal_agg
            CLI->>ACT: 标准化 qpos + 图像，不传目标动作
            ACT-->>CLI: z=0 的预测动作块
        end
        CLI->>CLI: 选取同刻预测或指数加权，反标准化
        CLI->>Env: step(action)
    end
```

默认 query_frequency 等于 chunk 长度；启用 temporal_agg 后为 1，即每控制步推理一个重叠 chunk，再对同一时刻预测加权。原代码用全动作分量非零判断 prediction slot 已填充，这有可能误丢含合法归一化零值的预测；候选按旧到新排列，权重为 `exp(-0.01*i)`，因此不是最新预测权重最大。部署复现应核对具体实现而不是通用化改写。

### LeRobot 版（固定提交 9e5ee98）函数级时序图

以下节点均来自 LeRobot 源码（路径相对 `src/lerobot/`），已对照阅读：`policies/act/modeling_act.py`、`configuration_act.py`、`processor_act.py`、`scripts/lerobot_train.py`、`scripts/lerobot_rollout.py`、`inference/sync.py`。

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Train as scripts/lerobot_train.py::train
    participant Fac as policies/factory.py::make_policy
    participant Pol as ACTPolicy (modeling_act.py)
    participant Net as ACT 网络 (nn.Module)
    participant Roll as scripts/lerobot_rollout.py::rollout
    participant Eng as inference/sync.py::SyncInferenceEngine
    participant Robot as 机器人
    Dev->>Train: lerobot-train --policy.type=act
    Train->>Fac: make_policy(cfg, ds_meta)
    Fac-->>Train: ACTPolicy(config) 内含 ACT(config)
    loop 每个训练 step
        Train->>Pol: update_policy 内调用 policy(batch)
        Pol->>Net: model(batch)（OBS_IMAGES 为各相机图像列表）
        Note over Net: use_vae 且 training 时：VAE 编码器吃 [cls, 状态, 动作序列] 得 mu 与 log_sigma_x2，重参数化采样 z；否则 z 取全零
        Net->>Net: ResNet 骨干取各相机 feature_map，与 z、状态 token 拼接送 ACTEncoder
        Net->>Net: ACTDecoder 以全零 query（长度 chunk_size）交叉注意力，action_head 输出动作块
        Net-->>Pol: actions_hat, (mu, log_sigma_x2)
        Pol-->>Train: loss = L1(带 pad 掩码) + kl_weight * KLD
        Train->>Train: accelerator.backward(loss)
    end
    Dev->>Roll: lerobot-rollout（部署）
    Roll->>Eng: build_rollout_context 创建 SyncInferenceEngine
    loop 每个控制 tick
        Eng->>Pol: select_action(obs)（先经 preprocessor 归一化）
        alt temporal_ensemble_coeff 不为 None
            Pol->>Pol: predict_action_chunk 后 ACTTemporalEnsembler.update 做指数加权在线平均
        else 默认
            Pol->>Pol: 队列为空时 predict_action_chunk，取前 n_action_steps 个入 deque 并逐个 popleft
        end
        Pol-->>Eng: 单步动作（postprocessor 反归一化）
        Eng->>Robot: 发送动作
    end
```

## LeRobot 实现要点

- **身份核对：** LeRobot 文档 `docs/source/policy_act_README.md` 的论文链接指向 ALOHA 项目页，引用为 arXiv:2304.13705；`ACTPolicy` 类 docstring 也指向同一论文与 `tonyzhaozh/act`。与本页论文身份一致。
- **默认配置（`configuration_act.py` 读到的值）：** `chunk_size=100`、`n_action_steps=100`、ResNet-18（ImageNet 预训练）、`dim_model=512`、`n_heads=8`、编码器 4 层、解码器 **1 层**、`use_vae=True`、`latent_dim=32`、`kl_weight=10.0`、`optimizer_lr=1e-5`。
- **与原版的差异说明（源码注释）：** 原版 ACT 配置写的是 7 层解码器，但 LeRobot 注释称原版代码存在 bug 使只有第 1 层被用到（引用 `tonyzhaozh/act` issue #25），因此 LeRobot 把 `n_decoder_layers` 设为 1 以匹配实际行为。
- **时间集成默认关闭：** `temporal_ensemble_coeff=None`，默认走「整块执行」的动作队列；开启时必须 `n_action_steps=1`（否则 `__post_init__` 抛 `NotImplementedError`），每步都要重新推理。注释写明原版 ACT 开启时系数为 0.01；LeRobot 的权重 `w_i=exp(-coeff*i)`，`w_0` 对应最旧动作。
- **限制：** `n_obs_steps` 只能为 1（`__post_init__` 校验）；`vision_backbone` 必须是 torchvision ResNet 变体。
- **文档（`docs/source/act.mdx`）称：** 约 80M 参数、单 GPU 数小时可训、常见 50 条示范起步；这些为文档表述，未在本仓库复现核实。

## 局限与风险

- **无语言：** 不是 VLA；指令跟随要另接。
- **开环 chunk：** 过长会在扰动下崩。
- **专家类型：** 脚本/遥操作分布不同，见 ParcelStow 时间鲁棒性讨论。

## 与其他工作对比

| 工作 | 相对本页 |
|------|----------|
| [Diffusion Policy](./paper-diffusion-policy.md) | 去噪生成 chunk |
| [OpenVLA](./paper-openvla.md) | 语言条件 + 大模型 |
| [why-AC 论文](./paper-why-action-chunking-improves-bc.md) | 解释 chunk 为何有效 |

## 关联页面

- [Action Chunking](../methods/action-chunking.md)
- [滚动预测执行](../concepts/receding-horizon-policy-execution.md) — ACT TE 与 DP RH 对照
- [Diffusion Policy](./paper-diffusion-policy.md)
- [Why Action Chunking Improves BC](./paper-why-action-chunking-improves-bc.md)
- [ParcelStow](./paper-parcelstow.md) — ACT 在 G1 包裹插入上的速度扫频：标称 100%，\(r=2\) 53%
- [VLA/WM 14 篇路线](../overview/vla-wm-reading-roadmap-14-papers-technology-map.md)
- [LeRobot](./lerobot.md) — 本页的 LeRobot 实现所在框架

## 推荐继续阅读

- [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
- [tonyzhaozh/act](https://github.com/tonyzhaozh/act)

## 参考来源

- [act_arxiv_2304_13705](../../sources/papers/act_arxiv_2304_13705.md)
- [具身智能研究室 VLA/WM 阅读路线](../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md)
- [act-aloha](../../sources/repos/act-aloha.md)
- [lerobot](../../sources/repos/lerobot.md) — 固定提交 9e5ee98 的 ACT 实现与文档
- [LeRobot ACT 文档](https://github.com/huggingface/lerobot/blob/9e5ee9859480e425a97a6836bb3fee479539beb5/docs/source/act.mdx)
