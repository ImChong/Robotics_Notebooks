---
type: entity
tags: [paper, humanoid, loco-manipulation, sim2real, visual-rl, flow-matching, grpo, behavior-cloning, unitree-g1, molmospaces, ucla, ai2, uw]
status: complete
updated: 2026-11-30
original:
  - ../../sources/papers/fetchman_arxiv_2608_17027.md
arxiv: "2608.17027"
project: https://orayyan.com/fetchman.html
code: https://github.com/omarrayyann/FetchMan
related:
  - ../tasks/loco-manipulation.md
  - ./paper-viral-humanoid-visual-sim2real.md
  - ./paper-doorman-opening-sim2real-door.md
  - ./unitree-g1.md
  - ../methods/imitation-learning.md
  - ../methods/vla.md
  - ./paper-temporal-grpo.md
sources:
  - ../../sources/papers/fetchman_arxiv_2608_17027.md
  - ../../sources/sites/fetchman-orayyan.md
  - ../../sources/repos/fetchman.md
summary: "FetchMan（arXiv:2608.17027，UCLA×AI2×UW）：MolmoSpaces 15 万场景脚本演示 → DINOv3+DiT BC → Flow-GRPO 破 BC 顶；G1 真机 loco-manip 零样本 73.3%；仿真数据、训练代码、固定 reset 基准和权重已公开；发布基准与论文表 1 应分开读。"
---

# FetchMan: Learning Visual Humanoid Loco-Manipulation Policies from Simulated Experiences | 从仿真经验学习视觉人形移动操作

**FetchMan**（*Learning Visual Humanoid Loco-Manipulation Policies from Simulated Experiences*，[arXiv:2608.17027](https://arxiv.org/abs/2608.17027)，[项目页](https://orayyan.com/fetchman)）来自 **加州大学洛杉矶分校（UCLA）**、**艾伦人工智能研究所（Allen Institute for AI）** 与 **华盛顿大学（University of Washington）**：在 **MolmoSpaces** 程序化场景中生成 **~15 万** 脚本演示，**BC** 克隆后以 **Flow-GRPO** 稀疏奖励 refinement，在 **Unitree G1** 上 **零样本** 行走抓取。

## 一句话定义

FetchMan 用仿真脚本示范预训练 G1 行走抓取策略，再用 Flow-GRPO 的抓起成功奖励改善行走与抓取的衔接，最后不经真机微调部署。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BC | Behavior Cloning | 监督克隆脚本演示 |
| GRPO | Group Relative Policy Optimization | 组内相对优势、无 critic |
| Flow-GRPO | Flow Matching + GRPO | 给 flow 采样加 Gaussian SDE 得逐步 log-lik |
| WBC | Whole-Body Control | SONIC 低层跟踪 base 命令 |
| G1 | Unitree G1 Humanoid | 论文真机平台 |
| SR | Success Rate | 任务成功率 |
| RL | Reinforcement Learning | Flow-GRPO 在线 refinement |
| DiT | Diffusion Transformer | 动作头架构 |

## 为什么重要

- **环境泛化 loco-manip：** 相对 [VIRAL](./paper-viral-humanoid-visual-sim2real.md) / [DoorMan](./paper-doorman-opening-sim2real-door.md) 的窄环境结构，FetchMan 强调 **15 万+ 场景/5 万+ 物体** 分布。
- **BC 天花板机制清晰：** 脚本控制器含 **不可观测相位**（nav↔reach↔manip），在本文的单碗任务中，由 5 万加到 15 万示范仍约 67%；作者归因于脚本相位对策略不可见，并未证明模仿学习普遍有同一上限。
- **Flow-GRPO 补 walking：** manip 已克隆好（~75%）；RL 增益主要在 **base reposition** 与 loco-manip 切换。
- **Sim2Real 两要素：** 冻结 **DINOv3** + **delta 动作**；换 SigLIP 或 absolute 动作真机 loco-manip **≈0%**。
- **FetchMan-Bench：** 固定 held-out 场景与 manipulation / loco-manipulation 双指标，便于横向对比；发布版可重放固定初始状态，结果不与论文表格混用。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | UCLA；Allen Institute for AI；UW |
| **平台** | Unitree G1 + Dex1-1；SONIC 低层 @50 Hz |
| **观测** | 头 fisheye + 腕 RGB + 本体；10 Hz 策略 |
| **动作** | 15 维：base vel/height + 上身/夹爪目标 |
| **数据** | ~150k 场景 bowl-pick；~650 h；单 L40S ~40 GPU-h 采集 |
| **开源** | [仿真源码与基准](https://github.com/omarrayyann/FetchMan) · [Ai2 数据](https://huggingface.co/datasets/allenai/fetchman-data) · [四组作者权重](https://huggingface.co/omarrayyann/fetchman)。代码仓未见根级许可，权重未标许可；数据卡标 ODC-BY 1.0 |

## 核心原理

**Stage 1 — 数据：** MolmoSpaces 采样 house/object/start；特权 \(\pi_{\text{ctrl}}\) 规划 A* 路径并分相位执行；每 episode DR（纹理、光照、相机内外参、支撑面高度等）。

**Stage 2 — BC：** 冻结 [DINOv3](./paper-rcl-2508-10104-dinov3.md) ViT-B/16 → DiT flow-matching 预测 H=16 chunk、执行前 8；**delta** 重参数化 11 维绝对目标。

**Stage 3 — Flow-GRPO（论文 v2 §5.3）：** 把确定性 flow 更新改为高斯转移以计算逐步 log-likelihood。单物体每次更新 32 组×8，多物体为 64 组×8，同组共享初始任务；只对有成有败的组计算相对优势，使用 PPO 式双裁剪与按 episode 长度归一化。抓起成功给 1，否则给 0；对冻结 BC 的 KL 在单物体 β=0、多物体 β=0.01。

### 流程总览

```mermaid
flowchart TB
  ms["MolmoSpaces 采样\nhouse / object / start"]
  script["特权 pi_ctrl 演示\n~150k episodes"]
  bc["DINOv3 + DiT BC\ndelta chunk"]
  grpo["Flow-GRPO\n稀疏 grasp 奖励"]
  sim["FetchMan-Bench\n100 held-out"]
  real["G1 真机 zero-shot"]
  ms --> script --> bc --> grpo
  grpo --> sim --> real
```

## 源码运行时序图

以下按作者公开的仿真实现（提交 `e2fbd777`），不是论文真机部署时序。

```mermaid
sequenceDiagram
  participant C as collect_parallel.sh / main.py
  participant D as Merge / LeRobot 数据
  participant B as train/main.py
  participant R as rl/main.py / Flow SDE
  participant E as benchmark/main.py / VecEnv
  C->>D: 多 worker 脚本采集后由 merge_datasets.py 合并分片
  D->>B: 读取观测、动作与验证划分，训练 BC
  B->>R: 载入 BC checkpoint
  loop 每次 RL 更新
    R->>R: 同组共享任务初态，带 SDE 噪声 rollout
    R->>R: 过滤全成全败组，重算对数概率并更新策略
  end
  R-->>E: 提供 BC 或 RL checkpoint
  E->>E: 加载 JSONL 并恢复场景、位姿与外观
  E->>E: 不注入逐步 SDE 噪声，分 seed 重放并汇总成功率
```

## 工程实践

| 项 | 内容 |
|----|------|
| **开源跟进** | 入口和资源见[仓库核查](../../sources/repos/fetchman.md)；优先核对 JSONL、场景资产、checkpoint、采样参数及依赖版本，再比对成功率 |
| **分层命令** | 固定 SONIC 低层；策略只出 15 维语义命令——与 VIRAL/DoorMan 同类 factorization |
| **BC 上限诊断** | manip SR 高、loco-manip 低 → 优先 RL refinement 而非加演示 |
| **Sim2Real** | 本文 BC 对照中，换所测 SigLIP 或 absolute 配置后各 10 次真机远距试验均失败；更换配置时先重新做同任务真机验证 |
| **多物体** | dino.txt 文本 token；350k 演示；G=64 因 uniform 组更多 |
| **算力** | 数据生成 ~40 GPU-h；RL 阶段需大规模并行 identical-reset 组 |

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [VIRAL](./paper-viral-humanoid-visual-sim2real.md) | 同 G1 视觉 sim2real、同「策略只出语义命令 + 固定低层」分层；VIRAL 环境结构窄，FetchMan 押 **15 万场景 / 5 万物体** 的 MolmoSpaces 分布泛化 |
| [DoorMan](./paper-doorman-opening-sim2real-door.md) | 同用 GRPO 自举 loco-manip，但任务是铰接开门；FetchMan 是 fetch/reach-pick，且明确把 RL 预算指向 **base reposition** 而非 manip |
| 纯加演示的 BC scaling | 同一脚本分布单碗 5 万→15 万示范未越过约 67%，支持本文的部分可观测解释；更改专家、历史输入或训练目标可能改变上限 |
| [Temporal GRPO](./paper-temporal-grpo.md) | 同为 GRPO 变体但问题轴不同：Temporal GRPO 修 VLA 的阶段信用，FetchMan 的 Flow-GRPO 是给 flow-matching 采样加 Gaussian SDE 以拿到逐步 log-lik |
| 端到端 WBC / 不固定低层 | FetchMan 冻结 SONIC @50 Hz，策略只出 15 维命令——换来 zero-shot transfer，代价是 gait/stance 不可 adapt |
| SigLIP 骨干 / absolute 动作 | 论文表 2 对 BC 的两个单因素对照分别为 0/10；不是所有视觉编码器或动作形式都失败的证明 |

## 局限与风险

- **无历史：** 单帧策略难推断脚本 相位；加 history 增 token 成本未 ablate。
- **固定 SONIC：** 不能 adapt  gait/stance；重物体或大扰动超出低层包络。
- **任务：** 仅 fetch/reach-pick；未覆盖铰接/长程组合技能。
- **复现边界：** 已核对公开仿真入口及数据/权重清单，未运行仿真或真机；固定 reset 也不代表不受采样 seed 影响，公开仓未核实完整真机部署工具链。

## 实验与评测

| 方法 | Sim manip | Sim loco-manip | Real manip | Real loco-manip |
|------|-----------|----------------|------------|-----------------|
| BC | 75.0±4.3 | 67.0±4.7 | 72.7±9.5 | 56.7±9.0 |
| BC+RL | 79.0±4.1 | **83.0±3.8** | 77.2±8.9 | **73.3±8.1** |

以上是论文 v2 表 1（单位 %，± 为标准误）：两个仿真口径各 100 初始状态，真机纯操作 22 次、完整任务 30 次。真实完整任务的 73.3% 对应 22/30。多物体论文结果为仿真 40% → 62%，真机只给定性演示。

**发布版基准（仓库 README，作者报告，非本次实跑）：** 固定 reset 的 `bowls` 100 条，BC 62% → BC+RL 79%；`all` 450 条，29% → 42%。不能将 79% 当作论文表 1 的 83% 被推翻，也不能把 450 条基准的 42% 与论文 50 条的 62% 当作同条件退步。

## 结论

**FetchMan 证明：MolmoSpaces 规模合成数据 + 分层 WBC 可以 zero-shot G1 loco-manip，但 BC  alone 不够，Flow-GRPO 才是破 walking 瓶颈的关键。**

1. 拆开近距纯操作与远距全任务，定位增益出现在接近／重定位还是抓取。
2. 重做编码器和动作参数化消融，注明真实样本量，不从 0/10 推广成硬件无关的结论。
3. **真影响：增益在 loco-manip 不在 manip** — 克隆已够好，RL 预算应瞄准行走/handoff。
4. **次要代价：固定 SONIC** — 平衡/步态不可 adapt。
5. 先跑发布版固定 reset 小基准，保留 checkpoints、场景、seed、重复次数；不要把公开 README 和论文表拼作横评。
6. **多物体初步可行** — 62% sim loco-manip，仍低于单物体 83%。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 将大规模脚本示范的行为克隆环节与后续策略优化对应起来。
- [Loco-Manipulation 任务](../tasks/loco-manipulation.md)
- [VIRAL](./paper-viral-humanoid-visual-sim2real.md) — 同 G1 视觉 sim2real 对照
- [DoorMan](./paper-doorman-opening-sim2real-door.md) — GRPO 自举的另一 loco-manip 实例
- [Unitree G1](./unitree-g1.md) — 硬件平台
- [Temporal GRPO](./paper-temporal-grpo.md) — VLA 侧 GRPO 变体（不同问题）

## 参考来源

- [FetchMan 论文归档](../../sources/papers/fetchman_arxiv_2608_17027.md)
- [FetchMan 项目页归档](../../sources/sites/fetchman-orayyan.md)
- [FetchMan 官方仓库归档](../../sources/repos/fetchman.md)

## 推荐继续阅读

- 项目页 — <https://orayyan.com/fetchman>
- [官方 GitHub 与复现入口](https://github.com/omarrayyann/FetchMan) · [公开数据](https://huggingface.co/datasets/allenai/fetchman-data) · [权重](https://huggingface.co/omarrayyann/fetchman)
- Flow-GRPO — <https://arxiv.org/abs/2505.05470>
- MolmoSpaces — <https://arxiv.org/abs/2602.11337>
