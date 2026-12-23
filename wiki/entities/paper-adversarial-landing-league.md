---
type: entity
project_id: adversarial-landing-league
tags: [paper, rocket-landing, lunar-landing, optimal-control, reinforcement-learning, ppo, domain-randomization, adversarial-training, upm, university-of-arizona, indra-sistemas, urjc]
topic: [model-based-control, reinforcement-learning]
status: complete
updated: 2026-12-23
arxiv: "2612.22440"
code: https://github.com/RocketNeurons/adversarial-landing-league
original:
  - ../../sources/papers/adversarial_landing_league_arxiv_2612_22440.md
sources:
  - ../../sources/papers/adversarial_landing_league_arxiv_2612_22440.md
  - ../../sources/repos/adversarial-landing-league.md
related:
  - ../concepts/powered-descent-guidance.md
  - ../concepts/domain-randomization.md
  - ../methods/ppo.md
  - ../methods/reinforcement-learning.md
  - ../methods/lossless-convexification.md
  - ./paper-rarl-robust-adversarial-rl.md
  - ./paper-alphastar.md
summary: "UPM / 亚利桑那大学 / Indra Sistemas / URJC（arXiv:2612.22440）：用非对称对抗联赛（growing population + PFSP + 精确 RCS 力矩权威度检查）鲁棒化 6-DoF 月球着陆神经策略；s8 下种群平均成功率从 DR 基线的 62±6% 升至 98.2±0.4%，标称偏差 1.50 m 反优于 DR（2.23 m）；已 MIT 开源 C/PufferLib 仿真器、代码与 144 个权重。"
---

# Adversarial Landing League（种群对抗强化学习行星着陆）

**Robustifying Neural Policies for Planetary Landing through Population-Based Adversarial Reinforcement Learning**（[arXiv:2612.22440v1](https://arxiv.org/abs/2612.22440)，UPM / University of Arizona / Indra Sistemas / URJC）把 AlphaStar 式联赛训练引入 6-DoF 动力下降行星着陆：让带万向节主发动机与 16 个 RCS 推力器的着陆策略，与不断增长、施加强物理有界扰动和执行器故障的对手种群进行非对称零和博弈，在几乎不损失标称着陆精度的前提下显著超越传统域随机化（DR）鲁棒性。

## 一句话定义

**一套面向 6-DoF 行星着陆的双策略非对称对抗联赛框架：用精确力矩权威度检查约束的 5 通道有界扰动包络与不断增长的对手种群（含热启动/中段/全历史对手）持续挖漏洞，并通过 PFSP 混合课程与严格晋级门控迭代加固着陆策略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DRL | Deep Reinforcement Learning | 本文用于同时训练着陆控制器与扰动对手的深度强化学习范式 |
| GNC | Guidance, Navigation and Control | 制导、导航与控制；本文策略将 6-DoF 制导与控制合并进单一神经网络 |
| RCS | Reaction-Control System | 姿态控制推力器系统；本文 Apollo 量级着陆器配置 16 个 440 N 开关推力器 |
| RARL | Robust Adversarial Reinforcement Learning | 经典单对手零和对抗鲁棒 RL；本文针对其“过拟合单一对手”扩展为种群联赛 |
| PFSP | Prioritized Fictitious Self-Play | 优先虚拟自博弈采样，按着陆策略对各历史对手的失败率加权抽样以兼顾攻克难敌与防遗忘 |
| MinGRU | Minimal Gated Recurrent Unit | 隐藏状态线性更新的轻量门控循环单元，可用并行扫描高效训练序列 |
| PPO | Proximal Policy Optimization | 本文着陆策略与扰动对手共用的近端策略优化算法 |
| DR | Domain Randomization | 域随机化；本文以结构化随机扰动微调的 $\pi_S$ 作为行业基线对照 |

## 为什么重要

- **揭示 DR 在高维序贯协同扰动下的盲区**：随机采样几乎不可能撞上“先在头 2 秒永久关闭削弱最弱轴向力矩权威度的 4 个 RCS，再沿同一对角轴施加持续外力矩与推力偏斜”的协同攻击。论文中 $\pi_S$ 在结构化随机测试集上成功率高达 **99.99%**，但在相同物理包络内的首轮单对手 $\alpha_0$ 攻击下平均成功率跌至 **39.7%**（$s_6$ 以上几乎全部崩溃）。
- **解决单对手 RARL 的过拟合与遗忘**：同组早期 3-DOF 工作（[arXiv:2610.20252](https://arxiv.org/abs/2610.20252)）已观察到对单一对手训练会导致过度特化并在低扰动区掉点。本文引入“只增不删的冻结对手档案 + 25% 标称 + 25% 随机 + 50% PFSP 对手混合课程 + 严格晋级门控”，把鲁棒性从“防住一个对手”推向“覆盖不断演化的失败模式”。
- **物理公平且极高吞吐的工程范本**：作者提出微秒级精确 RCS 力矩权威度检验（确保最弱方向剩余力矩 ≥ 1.5 倍对手力矩上限），避免对手把任务变成数学上无解；同时用 C + PufferLib 4.0 实现单张 L40S 上 `1.5–3×10⁵` steps/s 的双策略训练，并 MIT 开源全部代码与 144 个策略权重，显著降低复现门槛。

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 论文标题 | Robustifying Neural Policies for Planetary Landing through Population-Based Adversarial Reinforcement Learning |
| 作者 | Miguel Leiva-Vélez, Andrea Scorsoglio, Nicolas Gaston Rozado, Hodei Urrutxua, Víctor Rodríguez-Fernández, Roberto Furfaro |
| 机构 | 马德里理工大学（UPM）、亚利桑那大学（University of Arizona）、英德拉系统公司（Indra Sistemas）、胡安·卡洛斯国王大学（URJC） |
| 版本 / 日期 | arXiv:2612.22440v1（2026-12-14 提交，`eess.SY`，36 页 9 图 6 表） |
| 前作区分 | 同组 3-DOF 单对手前作：[arXiv:2610.20252v2](https://arxiv.org/abs/2610.20252)（2026-10）；本文扩展至 6-DoF、力矩权威度规则与种群对抗联赛 |
| 开源状态 | **已开源**（MIT License；GitHub 仓库含 C/PufferLib 仿真器、联赛训练/评估代码及 Release `v1.1` 144 个策略权重） |
| 仿真与网络 | Apollo 登月舱量级刚体（`10,334 kg`、`27,000 N`、`16×440 N` RCS、`±6°` 万向节）；双端均 3×128 MinGRU（着陆 158,739 / 对手 161,305 参数） |

## 核心原理

### 流程总览

以下流程图依据 arXiv:2612.22440v1 §2–§3（Fig. 3–4 与 Table 4–5）绘制，展示“四阶段预热 + 十轮非对称对抗联赛 + 新对手审计”闭环：

```mermaid
flowchart TD
  W1["阶段 1：标称策略 pi_0 (无扰动, Protein 400 次扫参)"] --> W2["阶段 2：随机鲁棒策略 pi_S (25% 标称 + 75% 结构化随机/OU, 100 次扫参)"]
  W2 --> W3["阶段 3：首轮对手 alpha_0 (攻击冻结 pi_S, 48 次扫参)"]
  W3 --> W4["阶段 4：微调超参冻结 (24 次扫参)"]
  W4 --> CHAMP["当前冠军 pi_L^(k) 与对手种群 A"]
  CHAMP --> ATK["Attack：8 个新对手 (scratch / warm / midrange / history 各 2 种子)"]
  ATK -->|"全部冻结并加入 A"| RANK["评估冠军对全部 A 的成功率 p_i"]
  RANK -->|"PFSP 加权 (活跃上限 40)"| DEF["Defend：挑战者微调 (25% 标称 + 25% 随机 + 50% A)"]
  DEF --> GATE{"晋级门控：worst 与 mean 均提高 >2 SE 且标称/精度/燃料达标?"}
  GATE -->|"通过"| CHAMP
  GATE -->|"未通过 (最多 2 种子)"| KEEP["保留原冠军"]
  KEEP --> CHAMP
  CHAMP -->|"达 10 轮或早停"| AUDIT["Audit：从头训练更长预算新对手 (1e9 / 2e9 步) 体检"]
```

### 1. 6-DoF 着陆模型与公平扰动包络

- **飞行器（Table 1）：** 边长 4 m 刚体立方体，初始质量 `10,334 kg`，固定转动惯量 `27,557 kg·m²`，主推力上限 `27,000 N`（`I_sp = 311 s`，月面重力 `1.625 m/s²`），万向节偏转 `±6°`、摆率 `0.2°/s`，顶部四角 A–D 各 4 个 `440 N` 开关 RCS（每个产生 `880 N·m` 两轴力矩），4 条长 1.5 m 着陆腿落于 8 m 见方。**假设主推力始终过质心**，万向节仅改变推力方向而不产生力矩，姿态完全由 RCS 控制。
- **5 通道 25 维物理有界扰动（§2.3, Table 2）：** 由单一严重度 $s\in[0,1]$（评测网格 $s_j = j/16,\ s_0=0\ldots s_8=0.5$）统一缩放，训练时将并行环境按 8 等分子区间分层采样 $s$ 以防遗忘中等扰动：
  - 外力 $\mathbf{F}_d$（上限 $s\cdot 2500\text{ N}$）与外力矩 $\boldsymbol{\tau}_d$（上限 $s\cdot 2500\text{ N}\cdot\text{m}$）：单位球裁剪 + 一阶滤波 $\lambda=0.95$（时间常数约 2 s）。
  - 主推力损失 $\ell$（上限 $s\cdot 20\%$）：一阶滤波 $\lambda_T=0.98$（约 5 s），效率 $\eta=1-\ell$（损失推力不省燃料）。
  - 推力偏斜 $\delta$（俯仰/偏航上限 $s\cdot 5^\circ$）：限速 `1°/s`。
  - RCS 永久失效：16 维评分每 2 s 判定一次，得分 `>0.5` 者按序永久关闭（上限 $n_{\text{out}}(s)$）；**精确力矩权威度规则**要求每轴向保留 ≥3 个推力器，且最弱方向最大可用力矩 $h_{\min}=\min_{\mathbf{n}}\sum_i\max(0,\mathbf{n}\cdot\boldsymbol{\tau}_i)\ge 1.5\,s\,\tau_{\max}$（枚举垂直于任意两推力器力矩的方向，微秒级精确求得；完整状态 `3048 N·m`）。
- **观测增强与网络（§3.2, Table 3）：** 着陆策略输入 68 维**无噪声精确观测**，新增**近场缩放组**（6 维：最低脚高、水平偏移与速度按 `/50 m`、`/5 m/s` 缩放）和**扰动观测器残差组**（6 维：实测加/角加速度减去执行器与重力预期值）。双端均为线性编码器 + 3×128 **MinGRU** + 线性解码器；高斯动作经仿真器截断至 `[-1,1]`。

### 2. 奖励设计与非对称联赛机制

- **着陆奖励（Eq. 6–7）：** 沿参考速度场 $\mathbf{v}_{\text{ref}}(\mathbf{r})$ 的进度奖励（超速双倍惩罚），减去燃料、控制平滑与稳态姿态惩罚；终端成功 `+1`、失败/首触超限/撞机 `-1`。精度来自速度场收敛至停机坪中心，而非显式距离奖金。
- **对手奖励（Eq. 8）：** 以稀疏终端胜负为主（`-1.70 × o_k`），辅以反向稠密项（`-0.506 × r_k`）与指令抖动惩罚（`-0.022`）。
- **四类攻击策略与 PFSP（§3.5）：** 每轮 8 个对手（各 `5×10⁸` 步）包括 `scratch`（从头）、`warm`（从种群最强对手热启动）、`midrange`（仅下半程严重度）、`history`（对抗历史全部已晋级冠军）。防御挑战者按 $w_i = 0.4\frac{(1-p_i)^2}{\sum_j(1-p_j)^2}+\frac{0.6}{N}$（活跃池上限 `N=40`）抽样，既集中补强短板又保留旧敌重练。
- **晋级门控（§3.6）：** 挑战者在种群最差和平均成功率上均须领先冠军 `>2` 个二项标准误；且相对 $\pi_S$ / 冠军，标称成功率跌幅 ≤1 pp、随机跌幅 ≤1.5 pp、偏差增量 ≤1 m、触地速度增量 ≤0.5 m/s、燃料增量 ≤10%。

## 源码运行时序图

以下时序图对齐官方仓库 [`sources/repos/adversarial-landing-league.md`](../../sources/repos/adversarial-landing-league.md) 中的 `scripts/repeat_league.py`、`league/league.py`、`league/train.py`、`league/policy.py`、`league/ppo.py` 与 `ocean/planetary_landing_6dof_adversarial/` 实际调用路径：

```mermaid
sequenceDiagram
  autonumber
  actor CLI as scripts/repeat_league.py 或 league.league
  participant L as League (league/league.py)
  participant T as league/train.py
  participant P as MinGRUPolicy (league/policy.py)
  participant PPO as league/ppo.py
  participant ENV as C 扩展 (ocean/planetary_landing_6dof_adversarial)

  CLI->>L: run() 加载 foundation 冻结的 pi_0 / pi_S / alpha_0
  loop 每一轮 r = 0..rounds-1 (未触发早停)
    L->>L: strengths() 评估冠军对 archive 的成功率并选出 warm 起点
    L->>T: train_attackers() 启动 8 个攻击任务 (--train-role adversary)
    T->>ENV: 并行步进 8192 环境 (RK4 6-DoF + 扰动滤波 + 力矩权威度检查)
    T->>P: MinGRUPolicy 并行扫描 (_linear_scan) 前向推理
    T->>PPO: gaussian_gae() 与 ppo_update() (含 KL 早停)
    T-->>L: 冻结并写入新对手 checkpoint 至 archive
    L->>L: strengths() 重新排位并按 pfsp() 采样最多 40 个活跃对手
    L->>T: 启动防御挑战者 (--train-role lander, 25% 标称 + 25% 随机 + 50% archive)
    T->>P: 以 --anchor-checkpoint 约束标称 retention KL 并更新参数
    T-->>L: 输出挑战者 checkpoint
    L->>L: promote() 校验最差/平均成功率 >2 SE 及精度/速度/燃料容忍度
  end
  L->>T: audit() 训练从头 fresh 对手并运行 held-out 与 crossplay 评估
  L-->>CLI: 写出 final.json 与 final_metrics.csv
```

复现关键路径：CPU 侧 `make smoke`（拉取并补丁 PufferLib、编译 `planetary_landing_6dof_adversarial` 并运行 37 项测试）+ `make checkpoints`（下载 144 个策略权重）后，可用 `scripts/evaluate.py` 直接复核论文评估 JSON，或用 `scripts/repeat_league.py --smoke --device cpu` 试跑迷你联赛。

## 实验与评测

### 主表：留出集 9 级平均表现（Table 6，3 种子 × 2048 回合/级）

| 策略 | 标称成功率 | 标称偏差 (m) | 随机成功率 | vs $\alpha_0$ | 种群最难 (6 选 1 最低) | 新对手 `5×10⁸` | 新对手 `10⁹` | 新对手 `2×10⁹` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $\pi_0$（标称） | 99.8% | 1.33 | 35.0% | 11.4% | 11.1% | — | 11.2% | — |
| $\pi_S$（DR 基线） | 100% | 2.23 | 99.99% | 39.7% | 70.9% | — | 78.7% | — |
| $\pi_L^{(8)}$（第 8 轮） | 100% | 1.58 | 99.9% | 99.98% | 95.9% | — | 91.7% | — |
| **$\pi_L$（最终第 10 轮）** | **100%** | **1.50** | **99.9%** | **99.97%** | **91.9%** | **96.7%** | **82.2%** | **74.0%** |
| 重复联赛 1–3 范围 | 100% | 1.52–2.02 | 99.99% | 99.93%–99.98% | 95.2%–98.2% | — | 56.3%–99.6% | — |

### 关键消融与失效机制（§4.1–§4.4）

- **观测增强消融（$\pi_0$）：** 去掉近场缩放与扰动观测器残差组后，标称成功率从 **99.8%** 跌至 **95.1%**，平均落点偏差从 **1.3 m** 增至 **6.2 m**。
- **跨 4 次联赛稳定性（$s_8$ 最高严重度）：** 面对全部对手种群的平均成功率从 $\pi_S$ 的 **$62\pm6\%$** 提升至最终策略的 **$98.2\pm0.4\%$**。
- **单通道 vs 协同攻击（$s_4$，$\pi_S$ vs $\alpha_0$）：** 完整协同攻击成功率仅 **6%**；仅保留 RCS 失效为 **98%**；仅保留外部载荷/发动机退化为 **100%**。
- **从通用弱点到策略特异弱点：** 第 2 轮联赛的破防攻击在跨联赛互换中 **12/18** 配对有效，而最终策略的破防攻击仅 **1/18** 配对有效；第 6 轮起热启动对手破防率达 **16/40**（从头训练仅 **3/40**）。
- **纯随机长训对照：** 将 $\pi_S$ 仅用随机扰动继续训练与 $\pi_L$ 联赛同等总时长后，仍被 **4/4** 个最低预算（`5×10⁸` 步）新对手击破，证实收益来自对抗搜索而非训练步数。
- **触地速度是最窄裕度：** 晚期审计最强对手让 $\pi_L$ 在 256 回合中失败 203 次，全部因首触速度超 `1.5 m/s`（中位数 `1.7 m/s`），但保持竖直且落在垫上；再追加 1 轮 10× 预算的防御训练可重新覆盖该弱点。

## 与其他工作对比

| 维度 | 本文（`2612.22440`） | 3-DOF 前作（`2610.20252`） | Gaudet 等 6-DoF DRL（`1810.08719`） | RARL（`1703.02702`） | AlphaStar（Nature 2019） |
| --- | --- | --- | --- | --- | --- |
| 任务与动力学 | 6-DoF（万向节 + 16 RCS + 接触） | 3-DOF 质点平移 | 6-DoF（4 台推力器） | 连续控制/机器人基准 | StarCraft II RTS |
| 对手结构 | 非对称、不断增长的冻结种群 + PFSP | 单个循环网络对手 | 无对手（仅参数/外力噪声随机化） | 单个交替优化对手 | 对称联赛（历史策略 + 剥削者） |
| 扰动公平性 | 精确最小力矩权威度规则 + 5 通道滤波 | 有界增量扰动 | 质量/重力/惯量/外力噪声 | 预设位置外力 | 同规则对局 |
| 精度与代价 | 标称 1.50 m（优于 DR 2.23 m），燃料不增 | 低扰动区有轻度精度退化 | 米级（最差横向 `-5.2 m`） | 依赖对手强度超参 | Grandmaster 前 0.2% |
| 开源状态 | **已开源**（MIT + 144 权重） | 未核对代码仓库 | 仅论文归档 | 待核实 | 部分开源（无在线联赛） |

## 结论

**一句话总判：在 6-DoF 行星着陆中，对抗联赛把“鲁棒化”从盲目扩大随机采样范围变成“主动挖协同漏洞 → 晋级门控补洞”的持续军备竞赛，在几乎零标称精度代价下远超 DR。**

1. **只靠随机化无法验真安全边界**：$\pi_S$ 在 99.99% 随机通过率下仍被同包络协同攻击打至 39.7%（$s_4$ 仅 6%），蒙特卡洛覆盖不能替代对抗审计。
2. **协同而非单通道决定成败**：削弱最弱轴向 RCS 力矩权威度再叠加载荷/偏斜是核心杀招；评估时必须将故障与外扰联合建模。
3. **对手种群与 PFSP 是防过拟合关键**：冻结历史对手 + 25%/25%/50% 混合课程 + 严格晋级门控，避免了单对手 RARL 和早期 3-DOF 实验的退化。
4. **热启动对手是晚期体检主力**：从第 6 轮起热启动对手破防能力远强于从头训练（16/40 vs 3/40），鲁棒性评估必须标明对手预算与热启动策略。
5. **鲁棒性相对于对抗预算而言，而非形式化证明**：本研究算力内未见性能上限，但任何有限预算都不能替代正式验证；论文仅给出“无噪声精确观测 + 固定转动惯量 + 无质心偏移”的仿真实验室结果，真机迁移仍需叠加导航噪声与动力学未建模误差。

## 工程实践

- **关键复现与吞吐：** PufferLib 4.0 + C 仿真器 + 自定义 CUDA 双策略训练器；单张 L40 标称训练约 `3.4×10⁶` steps/s（`π_0` 约 1 分钟），单张 L40S 对抗训练约 `1.5–3×10⁵` steps/s（一轮 5–6 小时，10 轮 + 2 次审计约 `4.6×10¹⁰` 步、3 天）。
- **代码分层与配置：** 联赛调度在 `configs/league.json`（8 轮主配置）与 `configs/league_extension.json`（第 9–10 轮），预热在 `configs/foundation.json`，物理/扰动参数在 `configs/env_adversarial.ini`。
- **步长取舍：** 论文使用 `0.1 s` 控制周期与 RK4 积分；作者测试将积分细化 10 倍保持同指令后成功率/精度/触地速度在采样噪声内不变，但全环 100 Hz 会让 3 天训练膨胀至约 1 个月。
- **常见调参坑：** 必须对严重度 $s$ 做分层采样（8 个等分子区间），否则对手很快把所有通道拉满，导致着陆策略遗忘中低强度扰动；防御微调学习率需降至预热阶段的约 1/10（`2.2×10⁻⁴`）并配 `0.10` 线性 warmup。

## 局限与风险

- **无传感器噪声与导航误差：** 所有 68 维观测均为精确真值（无 IMU 漂移、视觉/激光雷达误差或状态估计滞后），真实任务需额外扩展部分可观测与感知误差模型。
- **简化动力学假设：** 主推力假定始终通过质心（忽略推进剂晃动、质心偏移和万向节产生的附加力矩），且转动惯量矩阵 $J$ 固定不变；扰动包络是通用数学测试床而非特定月球/火星任务环境拟合。
- **缺少形式化保证：** 与[无损凸化（LCvx）](../methods/lossless-convexification.md)等优化制导不同，神经网络策略在算力预算外仍可能被更高预算的新对手（如 `2×10⁹` 步下 `π_L` 降至 `74.0%`）找出策略特异漏洞，且重复联赛 3 在 `10⁹` 步新对手下曾跌至 `56.3%`。
- **燃料非最优：** 参考速度场以安全与精度为先，未追求燃料最优；作者指出后续可将参考场替换为 ZEM/ZEV 或燃料最优制导生成的引导场。
- **时间步长与计算代价：** 完整复现 10 轮联赛及全部审计/重复实验需约 `3.7×10¹¹` 总步数，个人开发者建议先用发布权重评估或运行 `--smoke` 试跑。

## 关联页面

- [动力下降制导（Powered Descent Guidance）](../concepts/powered-descent-guidance.md) — 本页所属的行星着陆制导概念总览
- [域随机化（Domain Randomization）](../concepts/domain-randomization.md) — 本文 $\pi_S$ 所代表的主流鲁棒化基线及对比语境
- [近端策略优化（PPO）](../methods/ppo.md) — 着陆策略与对抗种群共用的基础 RL 算法
- [强化学习（Reinforcement Learning）](../methods/reinforcement-learning.md) — 非对称零和对抗联赛所属的方法体系总览
- [无损凸化（Lossless Convexification, LCvx）](../methods/lossless-convexification.md) — 传统可证明约束制导路线，与学习型着陆的鲁棒性保证形成对照
- [Robust Adversarial Reinforcement Learning（RARL）](./paper-rarl-robust-adversarial-rl.md) — 单对手零和对抗 RL 先驱工作
- [AlphaStar](./paper-alphastar.md) — 对称联赛与 PFSP 思想的游戏域源头
- [火箭回收控制纵深路线](../../roadmap/depth-rocket-landing.md) — 本论文挂载于 Stage 6（全剖面回收与学习型方法）

## 参考来源

- [arXiv:2612.22440v1 论文原文归档](../../sources/papers/adversarial_landing_league_arxiv_2612_22440.md)
- [RocketNeurons/adversarial-landing-league 仓库归档](../../sources/repos/adversarial-landing-league.md)
- [同组 3-DOF 前作 arXiv:2610.20252](https://arxiv.org/abs/2610.20252)

## 推荐继续阅读

- 论文全文 HTML：<https://arxiv.org/html/2612.22440v1>
- 官方开源仓库与 4K 演示：<https://github.com/RocketNeurons/adversarial-landing-league>
- PufferLib 4.0（支撑高吞吐 C/CUDA 并行训练）：<https://github.com/PufferAI/PufferLib>
- Gaudet, Linares & Furfaro 2018（6-DoF DRL 动力下降先驱）：[归档](../../sources/papers/gaudet_2018_drl_6dof_powered_descent.md)
