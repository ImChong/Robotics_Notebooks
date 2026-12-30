---
type: concept
tags: [bfm, behavior-foundation-model, humanoid, whole-body-control, foundation-policy, pretraining, survey]
status: complete
updated: 2026-12-30
related:
  - ./foundation-policy.md
  - ./whole-body-control.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../entities/paper-bfm-survey-tpami-2025.md
  - ../entities/paper-behavior-foundation-model-humanoid.md
  - ../entities/paper-perceptive-bfm.md
  - ../entities/paper-p-bfm.md
  - ../entities/paper-seebfm.md
  - ../entities/paper-reactivebfm.md
  - ../entities/paper-scaling-bfm-humanoid.md
  - ../entities/paper-ttco-test-time-compute-humanoid-bfm.md
  - ../entities/nvidia-sonic.md
  - ../methods/beyondmimic.md
  - ../methods/dagger.md
  - ../queries/humanoid-motion-tracking-method-selection.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../entities/amass.md
  - ../entities/gr00t-wholebodycontrol.md
  - ../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md
original:
  - ../../sources/papers/bfm_survey_reading_arxiv_2506_20487_btm41.md
sources:
  - ../../sources/papers/bfm_survey_arxiv_2506_20487.md
  - ../../sources/papers/p_bfm_arxiv_2610_15833.md
  - ../../sources/sites/p-bfm-project-page.md
  - ../../sources/repos/awesome_bfm_papers.md
  - ../../sources/papers/bfm_humanoid_arxiv_2509_13780.md
  - ../../sources/papers/ttco_test_time_compute_humanoid_bfm_arxiv_2610_14896.md
  - ../../sources/sites/ttco-test-time-compute-humanoid-bfm.md
  - ../../sources/repos/bfm_ttc.md
  - ../../sources/papers/echo_bfm_arxiv_2611_25778.md
  - ../../sources/repos/echo-training.md
  - ../../sources/repos/echo-deploy.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
  - ../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md
summary: "Behavior Foundation Model（BFM）在大规模多样化行为数据上预训练广义行为先验，使人形全身控制可零样本或快速适应多下游任务；与 VLA 操作向基础策略互补，预训练常分 goal-conditioned、intrinsic-reward、forward-backward 三线，适应分微调与层次化控制两线。"
---

# Behavior Foundation Model（行为基础模型，BFM）

## 一句话定义

**Behavior Foundation Model（BFM）**：从 **大规模、多样化行为数据**（动捕、遥操作、自博弈交互等）学习 **可复用的全身行为先验**，使人形 **whole-body control（WBC）** 在换任务、换控制接口或换目标时 **少重训或零重训** 即可适应——是人形控制从「每任务一条 RL」走向「一个 checkpoint + 适应」的范式标签。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| WBC | Whole-Body Control | 人形多关节协调控制，BFM 主要服务层 |
| VLA | Vision-Language-Action | 高层语义策略，常与 BFM 低层执行叠加 |
| GC | Goal-conditioned Learning | 以外在目标/参考条件化全身技能扩展 |
| FB | Forward–Backward Representation | 无 reward 的转移表征，如 BFM-Zero 线 |
| DIAYN | Diversity Is All You Need | 内在奖励技能发现类预训练代表 |

## 为什么重要

- **填补 WBC 泛化缺口**：任务专用 RL/IL 在 DeepMimic、AMP、HOVER 等线上已能做出高难度动作，但 **换场景往往要重新奖励工程 + 重训**；BFM 把成本前移到 **一次预训练**。
- **与 VLA 基础策略分工明确**：[Foundation Policy](./foundation-policy.md) 主流解决 **操作向、多相机 + 语言** 的通用策略；BFM 解决 **全尺寸人形低层全身协调**（跟踪、locomotion、VR 遥操作、抗扰等），二者常在栈中 **上下叠加**（高层 VLA / 语言规划 → 低层 BFM）。
- **有系统化综述与活索引**：Yuan 等 TPAMI 2025 综述（arXiv:2506.20487）给出 **预训练三线 + 适应两线** taxonomy；[awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) 持续维护论文表，便于跟踪 SONIC、BFM-Zero、SENTINEL 等快速迭代方向。

## 流程总览（taxonomy）

综述与精选列表共用的 **预训练 → 适应** 主干如下（实线=数据/训练流，虚线=推理时组合）：

```mermaid
flowchart TB
  subgraph pretrain [预训练：学行为先验]
    direction TB
    gc["Goal-conditioned\n外在 reward + 大规模参考/动捕\n→ 跟踪、多模式 WBC"]
    ir["Intrinsic-reward\n自监督探索 / 技能发现\n→ DIAYN、RND 等"]
    fb["Forward–Backward\n无 reward 转移上 F/B 嵌入\n→ BFM-Zero、MetaMotivo"]
  end
  subgraph adapt [适应：接到下游]
    direction TB
    ft["微调\nFFT / LoRA / task token / 潜空间"]
    hier["层次化控制\nLLM·扩散高层 → BFM 低层执行"]
  end
  data["大规模行为数据\nAMASS·HumanML3D·遥操作…"]
  task["下游任务\n跟踪 / 到达 / 语言子目标 / 新动力学"]
  data --> gc
  data --> ir
  data --> fb
  gc --> bfm_ckpt["BFM checkpoint"]
  ir --> bfm_ckpt
  fb --> bfm_ckpt
  bfm_ckpt --> ft
  bfm_ckpt --> hier
  ft --> task
  hier --> task
```

## 预训练三线（怎么学先验）

| 路线 | 训练信号 | 典型能力 | 本库入口 |
|------|----------|----------|----------|
| **Goal-conditioned** | 外在 reward + 参考运动/目标状态 | Motion tracking、多模式 WBC、VR 遥操作 | [SONIC](../entities/nvidia-sonic.md)、[BFM 论文实体](../entities/paper-behavior-foundation-model-humanoid.md)（CVAE+掩码蒸馏）、[ScaleBFM](../entities/paper-scaling-bfm-humanoid.md)（PPO+Transformer scaling） |
| **Intrinsic-reward** | $r^{int}$：好奇心、多样性、覆盖 | 无显式参考的技能发现 | 综述列为历史/辅助线；人形 WBC 列表条目较少 |
| **Forward–backward** | 无 reward 转移；F/B 嵌入 + 测试时 reward 组合 | 零样本到达、跟踪、奖励优化 | 与 CVAE-BFM 对照：[BFM 实体页](../entities/paper-behavior-foundation-model-humanoid.md) § 同期工作（BFM-Zero） |

### Goal-conditioned 子脉络（最贴近人形真机）

- **跟踪驱动**：逐步对齐参考关节/姿态（DeepMimic 系）→ ASE/CALM/CASE 潜空间 → MaskedMimic / HOVER **多模式统一**。
- **本库已深读代表**：[BFM](../entities/paper-behavior-foundation-model-humanoid.md) 把多接口写成 **位级掩码 + CVAE + 在线蒸馏**；[ScaleBFM](../entities/paper-scaling-bfm-humanoid.md) 系统拆解 **PPO on-policy 数量 × 参考运动多样性 × Humanoid Transformer** 三轴 scaling，并以 **全局 integrated tracking** 刷新 SONIC 等跟踪基线；[SONIC](../entities/nvidia-sonic.md) 强调 **MoCap 规模 + 网络/算力 scaling**；[Perceptive BFM](../entities/paper-perceptive-bfm.md) 在 **保留 raw 参考接口** 前提下用 **机器人中心感知** 闭合操作者–环境失配（楼梯/块/户外真机）；[ReactiveBFM](../entities/paper-reactivebfm.md) 把 BFM/SONIC 类 tracker 与 **自回归运动扩散规划器** 闭合成 **真机可部署 reactive 系统**，用 prefix curriculum 缓解开环级联的 exposure bias；[GPC](../entities/paper-gpc-generative-pretrained-controllers.md)（SIGGRAPH 2026）在 **物理角色动画** 侧把 **FSQ 离散技能 + GPT 式下一 token 预测 + CoLA 微调** 推到 **>600 h** 规模——与 BFM 人形真机栈 **互补对照**（仿真生成式先验 vs 机器人执行器）。

## 适应两线（怎么接到新任务）

| 路线 | 做法 | 代表（awesome 列表） |
|------|------|----------------------|
| **微调** | 全参 / LoRA / 修改潜任务向量、Task Tokens、跨具身 PEFT | Fast Adaptation with BFM、Zero-Shot Dynamics Adaptation、[Any2Any](../entities/paper-any2any-cross-embodiment-wbt.md) |
| **层次化** | 高层生成子目标或 motion token，BFM 作低层 tracker | SENTINEL、BeyondMimic、LangWBC、LeVERB、CloSD、[ReactiveBFM](../entities/paper-reactivebfm.md)（闭环 AR 规划 + BFM 跟踪，真机 reactive WBC）、[GPC](../entities/paper-gpc-generative-pretrained-controllers.md)（离散 token 自回归生成式控制器 + PEFT，物理角色动画） |
| **测试时命令优化** | 冻结 BFM，在闭环仿真中搜索更合适的输入 motion command；按预算扩展采样计算，无需重训 | [TTCO](../entities/paper-ttco-test-time-compute-humanoid-bfm.md)（跨 HEFT、SONIC、TWIST2 降低跟踪误差，并从机器人轨迹离线生成 BFM 专属标签） |

与 [GR00T-WholeBodyControl](../entities/gr00t-wholebodycontrol.md) 叙事一致：**VLA / 语言 / 扩散规划** 与 **运动跟踪执行器** 分层的工程趋势。

## 与 Foundation Policy 的边界

| 维度 | Foundation Policy（本库概念） | BFM |
|------|------------------------------|-----|
| 主要平台 | 机械臂、移动底座、部分 wheeled humanoid | **全尺寸人形 WBC** |
| 输入模态 | 视觉 + 语言为主 | 本体感知 + **目标状态/掩码/潜变量** 为主 |
| 预训练数据 | 跨机器人操作演示、OXE 等 | **动捕、全身遥操作、仿真交互** |
| 代表 | RT-2、π₀、Octo、GR00T VLA 栈 | BFM4Humanoid、SONIC、BFM-Zero、HOVER |

二者可 **组合**：BFM 提供 **身体级 checkpoint**，Foundation Policy / VLA 提供 **任务级语义与感知**。

## 常见误区

1. **BFM ≠ 任意大规模 RL**：需具备 **跨任务行为先验 + 快速适应**；单任务专家策略不算 BFM。
2. **BFM ≠ VLA**：无语言/视觉条件也可是 BFM（如纯跟踪基础模型）；有语言的全身模型往往是 **层次栈上层**。
3. **同名不同法**：「BFM」同时指 **CVAE 掩码蒸馏**（arXiv:2509.13780）与 **BFM-Zero（FB+无监督 RL）**——读论文前先看 **预训练线**。

## 工程实践

以下依据 BFM 综述（arXiv:2506.20487）通读摘录，部署层面的判断属归纳：

- **控制频率与规模**：综述给出的典型控制频率为 50-100 Hz；BFM-Zero 约 44.5M 参数、SONIC 约 42M，属中小型网络，板载部署的难点更多在系统集成而非参数量。
- **选线**：要贴近真机，优先看带真机部署标记的 goal-conditioned 线（HOVER、TWIST/TWIST2、SONIC 等）；FB 线（BFM-Zero）的优势是给定奖励或目标即可零样本推断，代价是对离线数据覆盖与低秩假设敏感。
- **适应顺序（推断）**：先尝试潜变量 / 目标 / 奖励嵌入级的零样本适应，不够再用 LoRA、Task Tokens 等轻量微调，最后才考虑重训；语义任务交给上层 VLA / 语言 / 扩散规划。
- **Sim2Real 手段**：BFM-Zero 用域随机化、历史策略与大残差网络，零微调部署到 Unitree G1 与 Booster T1。

## 局限

- **Sim2Real**：综述指出当前 BFM 大多仍局限于仿真，大规模真机部署记录有限（本库实体页中已有若干真机案例，见上文各论文页）。
- **数据瓶颈**：Humanoid-X 约 16.4 万 clips / 240 h，Motion-X++ 约 12.0 万 / 180.9 h，AMASS 约 1.1 万 / 40 h，规模远小于 LLM 语料；缺少本体感觉 + 视觉 + 接触对齐的大规模数据。
- **具身泛化**：形态、执行器、传感器不匹配会使跨平台迁移不稳。
- **FB 线局限**：有限维 d 的低秩假设与离线数据覆盖不足可导致表征塌缩。
- **评测缺失**：综述指出缺少统一评测机制；风险层面还包括数据偏见、隐私与对抗扰动等安全问题。

## 关联页面

- [ExtendBFM](../entities/extendbfm.md)：将接触标签纳入全身控制接口，并用统一点集奖励衡量身体运动与物体响应。

- [S-BFM：稀疏时空目标控制](../entities/paper-s-bfm.md) — 以空间约束 FB 表征与时间条件闭环蒸馏，把过渡动作和节奏交给低层控制器。

- [BFM 综述（TPAMI 2025）](../entities/paper-bfm-survey-tpami-2025.md) — taxonomy 与活索引权威来源
- [Foundation Policy](./foundation-policy.md) — 操作向基础策略母概念
- [Whole-Body Control](./whole-body-control.md) — WBC 问题定义与 QP/学习法谱系
- [BFM（Behavior Foundation Model for Humanoid Robots）](../entities/paper-behavior-foundation-model-humanoid.md) — CVAE+掩码人形 WBC 单篇深读
- [Perceptive BFM](../entities/paper-perceptive-bfm.md) — raw 参考 + 地形感知 PMT/TCRS
- [ReactiveBFM](../entities/paper-reactivebfm.md) — 闭环 AR 规划 + BFM 跟踪，真机 reactive WBC
- [ECHO / γ-BFM](../entities/paper-echo-bfm.md) — MIAS 学习全身动作先验，CRA 从交互历史估计动力学上下文，用残差适配冻结先验。论文 v2 保留 ECHO 方法名，官方已公开训练和 G1 部署实现。
- [ScaleBFM](../entities/paper-scaling-bfm-humanoid.md) — BFM scaling 三轴配方与 Humanoid Transformer
- [TTCO](../entities/paper-ttco-test-time-compute-humanoid-bfm.md) — 冻结行为基础模型，通过采样优化缩小 motion command 的执行误差
- [GPC](../entities/paper-gpc-generative-pretrained-controllers.md) — FSQ 离散技能 + GPT 式预训练生成式控制器（>600 h，SIGGRAPH 2026）
- [SONIC](../entities/nvidia-sonic.md) — goal-conditioned scaling 代表
- [人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [人形 RL 运动控制身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
- [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md)
- [BFM 分类 01：Forward-backward 表征](../overview/bfm-category-01-forward-backward-representation.md)
- [BFM 分类 02：Goal-conditioned 学习](../overview/bfm-category-02-goal-conditioned-learning.md)
- [FB / BFM-Zero / INTACT / Mimic / VLA 任务空间表征对比](../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md) — FB 球相对 Mimic 曲线 / VLA 语义点的选型坐标
- [BFM 分类 03：Intrinsic reward 预训练](../overview/bfm-category-03-intrinsic-reward-pretraining.md)
- [BFM 分类 04：Adaptation](../overview/bfm-category-04-adaptation.md)
- [BFM 分类 05：Hierarchical control](../overview/bfm-category-05-hierarchical-control.md) — awesome 列表 + 公众号五类问题导读

- [P-BFM](../entities/paper-p-bfm.md) — FB 意图空间 + 深度感知地形适配，ERI 显式约束根运动
- [SeeBFM](../entities/paper-seebfm.md) — BFM-Zero 地形扫描后训练、双深度相机估计高度扫描；真机验证待完成

## 参考来源

- [具身智能研究室 · BFM 41 篇纵深（微信公众号）](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md)
- [BFM 综述（arXiv:2506.20487）](../../sources/papers/bfm_survey_arxiv_2506_20487.md)
- [awesome-bfm-papers 精选列表](../../sources/repos/awesome_bfm_papers.md)
- [BFM 论文来源笔记（arXiv:2509.13780）](../../sources/papers/bfm_humanoid_arxiv_2509_13780.md)
- [ECHO 论文 v2 核读](../../sources/papers/echo_bfm_arxiv_2611_25778.md) · [训练源码归档](../../sources/repos/echo-training.md) · [G1 部署源码归档](../../sources/repos/echo-deploy.md)
- [zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md](../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md) — 任务空间表征对照（知乎专栏）

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 按 taxonomy 分类的论文表与数据集表
- [A Survey of Behavior Foundation Model（arXiv:2506.20487）](https://arxiv.org/abs/2506.20487) — TPAMI 2025 全文
- [BFM 项目页](https://bfm4humanoid.github.io/) — CVAE 路线真机/demo
- [BFM-Zero](https://lecar-lab.github.io/BFM-Zero/) — forward-backward + 无监督 RL 对照
