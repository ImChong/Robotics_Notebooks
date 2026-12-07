---

type: entity
tags: [paper, humanoid, locomotion, perception, depth, end-to-end-vision, privileged-distillation, multi-critic, amp, sim2real, stairs, parkour, dagger, ppo, hit, honor-robotics, rss-2026, unitree]
status: complete
updated: 2026-12-07
arxiv: "2602.06382"
venue: "RSS 2026"
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../tasks/locomotion.md
  - ../methods/dagger.md
  - ../methods/reinforcement-learning.md
  - ../methods/amp-reward.md
  - ../concepts/privileged-training.md
  - ../concepts/domain-randomization.md
  - ../concepts/sim2real.md
  - ../concepts/terrain-adaptation.md
  - ./paper-ssr-humanoid-open-world-traversal.md
  - ./paper-cref.md
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ./paper-notebook-humanoid-parkour-learning.md
  - ./paper-eatr-stereo.md
  - ./extreme-parkour.md
  - ./unitree-g1.md
sources:
  - ../../sources/papers/now_you_see_that_arxiv_2602_06382.md
  - ../../sources/sites/now-you-see-that-github-io.md
  - ../../sources/repos/now_you_see_that.md
original:
  - ../../sources/papers/now_you_see_that_arxiv_2602_06382.md
summary: "Now You See That（arXiv:2602.06382，RSS 2026）用 8 步立体深度增广 + 多 critic/discriminator 特权 RL + vision-aware DAgger 蒸馏，使单策略从 raw 深度端到端穿越楼梯/沟壑/平台与跑酷场景，两台人形零样本 97.8% 实机成功率。"
---

# Now You See That：端到端视觉人形 Locomotion

## 一句话定义

**Now You See That**（*Learning End-to-End Humanoid Locomotion from Raw Pixels*，哈尔滨工业大学 / HONOR Robotics Team，arXiv:[2602.06382v2](https://arxiv.org/abs/2602.06382)，[项目页](https://hellod035.github.io/Now_You_See_That/)，RSS 2026）提出 **两阶段** 端到端视觉人形 locomotion 框架：先在 **特权 height scan** 上用 **分地形多 critic + 多 discriminator AMP** 学统一 teacher，再以 **vision-aware DAgger 蒸馏** 把控制知识迁到 **8 步立体深度噪声增广** 下的 **24×32 raw 深度**，使 **单策略** 零样本完成极端跑酷与 **30+ 级双向长楼梯**（Orbbec Gemini 336L 定制人形 **88/90 = 97.8%** 真机成功，并报告 **Unitree G1 + RealSense D435i** 户外上楼 **15/15** 跨平台验证）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习范式 |
| PPO | Proximal Policy Optimization | 特权 teacher 阶段的 on-policy 策略优化 |
| AMP | Adversarial Motion Priors | 分地形判别器提供的类人运动风格奖励 |
| DAgger | Dataset Aggregation | 学生在线 rollout、teacher 标注的行为蒸馏框架 |
| BC | Behavior Cloning | 行为克隆；本文仅为蒸馏损失之一 |
| DR | Domain Randomization | 动力学/接触与传感参数随机化 |
| Sim2Real | Simulation to Real | 仿真训练、真机零样本部署 |
| SR | Success Rate | 穿越地形不跌倒的 episode 占比 |
| PDR | Power Degradation Ratio | 真实风格噪声下相对干净深度的功率退化比 |
| RDT-Bench | Real-World Depth Transfer Benchmark | 本文提出的 CycleGAN 仿真–真实深度迁移评测基准 |
| CNN | Convolutional Neural Network | 学生策略处理 24×32 深度图的卷积编码器 |
| GRU | Gated Recurrent Unit | 融合本体与视觉/高程特征的 256 维循环模块 |
| MLP | Multi-Layer Perceptron | 特权高程编码器、Critic 主干与 Actor 动作网络 |
| KL | Kullback–Leibler divergence | 潜特征分布相对标准正态的 KL 正则 |
| EMA | Exponential Moving Average | 蒸馏阶段参数指数移动平均（衰减 0.997） |
| FID | Fréchet Inception Distance | RDT-Bench 中衡量 CycleGAN 翻译分布距离的指标 |
| SSIM | Structural Similarity Index Measure | 评估 CycleGAN 循环一致性的结构相似性指标 |
| PHP | Perceptive Humanoid Parkour | 人形深度跑酷多阶段对照路线 |
| SSR | Scaling Surefooted and Symmetric Humanoid Traversal | 单阶段深度 + 想象落脚对照路线 |

## 为什么重要

- **把「深度传感器本身」当作 sim2real 主战场：** 多数视觉 locomotion 只做简单高斯/ dropout 增广；本文用 **8 步管线** 系统模拟立体孔洞、距离相关噪声、Perlin 结构化干扰与标定漂移，并在 **RDT-Bench** 上相对 Humanoid Parkour Learning 提升 **+27.9% SR**、**−25.1% PDR**。
- **统一多地形 ≠ 单 value 硬扛：** 楼梯/平台、沟壑、粗糙地形动力学与风格冲突；**$K=3$ critic + $K=3$ discriminator** 让单 actor 仍能吃分地形梯度（相对 Single Critic/Disc. **+16.9% SR**）。
- **特权 height → 噪声深度 的可部署蒸馏：** 直接深度 RL 的 PDR 高达 **58.1%**；**DAgger + 去噪一致性 + KL** 把 teacher 迁到增广深度（仅 BC 仅 **86.0% SR**）。
- **人形端到端深度的「精细 + 极端」兼得：** 论文 Table I 自比声称同时覆盖 **长程无漂移楼梯** 与 **极端跑酷**；真机 **30+ 级连续楼梯**、**45 cm 宽沟**、野外/室内跑酷（项目页视频）。

## 流程总览

```mermaid
flowchart TB
  subgraph aug [深度增广管线]
    lr["左右干净深度"]
    sf["立体融合孔洞"]
    gn["距离相关高斯 + Perlin"]
    cal["标定/光学/像素失效"]
    crop["裁剪 24×32 · 0.3–2.0 m"]
    lr --> sf --> gn --> cal --> crop
  end
  subgraph s1 [Stage 1 · 特权 RL]
    hs["Height scan 693 维"]
    mc["K=3 Critic heads"]
    md["K=3 AMP Discriminators"]
    teach["Teacher μ_priv"]
    hs --> mc --> teach
    hs --> md --> teach
  end
  subgraph s2 [Stage 2 · Vision-aware 蒸馏]
    dep["增广深度 + 本体"]
    Lb["L_behavior BC"]
    Ld["L_denoise 干净↔增广一致"]
    Lk["L_kl 潜特征正则"]
    stud["Student μ_deploy"]
    dep --> stud
    teach --> Lb --> stud
    crop --> dep
    Ld --> stud
    Lk --> stud
  end
  subgraph real [零样本部署]
    cam["Gemini 336L / D435i"]
    hz["50 Hz 机载推理"]
    terr["楼梯·沟·台·跑酷"]
    cam --> hz --> terr
    stud --> hz
  end
```

## 核心原理

### 1）Realistic depth sensor simulation（准备期随机化 + 8 步增广）

- **启动期准备随机化（Table II）：** 环境启动时采样一次相机内参焦距缩放 $s_h, s_v \sim \mathcal{U}(0.90, 1.10)$、外参位置/姿态偏移 $\Delta p \sim \mathcal{U}(-0.05, 0.05)^3\text{ m}$ 与 $\Delta \theta \sim \mathcal{U}(-0.10, 0.10)^3\text{ rad}$，以及观测管线延迟 $d_{frame} \sim \mathcal{U}[2, 4]$ 帧。
- **立体融合（Stereo fusion）：** 依据基线 $b$ 与焦距 $f_x$ 计算左右视差对应 $u_r = u - \frac{f_x b}{d_{left}(u,v)+\epsilon}$，一致性阈值 $\tau\in[0.05,0.20]$，失败像素置零 → 再现遮挡与弱纹理 **孔洞**（消融去掉后 SR **−8.5%**，单项影响最大）。
- **光学像差与距离相关噪声：** 先用 $d*(W+I)$（$3\times3$ 核 $w_{ij}\sim\mathcal{U}(-0.05,0.05)$）模拟局部光学畸变，再按二次尺度 $\sigma(d)=|c_0+c_1 d+c_2 d^2|$（$c_i\sim\mathcal{U}(-0.03,0.03)$）加高斯噪声以拟合逆深度放大效应。
- **结构化 Perlin + 标定漂移 + 像素失效：** 5 octave、persistence 0.5 的 Perlin 噪声叠加随距离缩放的幅度 $\sigma_p(d)$；尺度因子 $s_i\sim\mathcal{U}(0.90,1.10)$；死像素/饱和像素概率 $p_{zero}=p_{max}=0.001$。
- **裁剪与归一化：** 深度裁剪至 $[0.3, 2.0]\text{ m}$ 并归一化到 $[0, 1]$，从 $30\times40$ 按 `(t=3, b=3, l=4, r=4)` 裁剪为 **24×32**，与真机预处理一致。

### 2）Privileged multi-critic / multi-discriminator RL

- **Teacher 观测：** $1.6\text{ m}\times1.0\text{ m}$ ego-centric height scan（0.05 m 分辨率，$21\times33=693$ 点）+ 96 维本体；20 个地形难度等级用于课程学习（Fig. 2）。
- **分地形 $K=3$ Critic 与 AMP Discriminator：** 按地形标签 $k(s_t)\in\{1,2,3\}$（楼梯与平台、沟壑、粗糙地形）路由 $V(s_t)=V_{k(s_t)}(s_t)$ 与 $D(s_t)=D_{k(s_t)}(s_t)$；Critic 共享高程编码器、GRU 与 MLP 主干（`256→512→256→128`），分出 Stair / Gap / General 三个 `128→1` 输出头（Table XI）；AMP 判别器输入 $\Phi_{amp}=[q_{rel}, \dot{q}_{rel}, v_{torso}^b, \omega_{torso}^b, g^b, p_{body}^b, q_{body}^b]$，每类配独立运动数据集。
- **分地形奖励塑形（Appendix D，Table XV）：** 楼梯/平台与粗糙地形用指数速度跟踪 $r_{vel}^{exp}$ 保稳态落脚；沟壑用方向速度跟踪 $r_{vel}^{dir}$ 且不惩罚超出指令的速度以积蓄动量；仅在楼梯/平台启用脚周裁剪高程标准差惩罚 $r_{contact}$，抑制踩踏台阶边缘。
- **动力学 DR（Table III）：** 随机化摩擦 $(0.4, 1.2)$、恢复系数 $(0.0, 0.4)$、质量 $(0.8, 1.2)$、COM $\pm0.03\text{ m}$、默认关节角偏置 $\pm0.03\text{ rad}$、armature $(0.5, 1.5)$、刚度/阻尼 $(0.9, 1.1)$、外推 $\pm1.2\text{ m/s}$ 与 IMU 偏置 $\pm0.04\text{ rad/s}$。

### 3）Vision-aware behavior distillation

- **DAgger 式在线蒸馏：** Student 策略输入增广深度（`1×24×32`）+ 96 维本体与环境交互，Teacher 在同状态读取 clean height scan 提供动作监督。
- **联合损失：** $\mathcal{L}_{total}=\mathcal{L}_{behavior}+\lambda_{denoise}\mathcal{L}_{denoise}+\lambda_{kl}\mathcal{L}_{kl}$（$\lambda_{denoise}=\lambda_{kl}=0.1$）。其中 $\mathcal{L}_{denoise}=\mathbb{E}[\|E(d)-E(\tilde{d})\|_2^2]$ 强制同帧干净/增广深度的编码一致；$\mathcal{L}_{kl}=\mathrm{KL}(\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))\parallel\mathcal{N}(0,I))$ 按 batch 统计防止特征坍缩。

## 源码运行时序图

**不适用**：官方 GitHub 仓库 `Hellod035/Now_You_See_That@70613d0`（2026-12-07 核对）当前仅包含 `README.md`（方法概述、arXiv/项目页/视频链接与 BibTeX 引用）和 `assets/promo_cover.jpg`，尚未发布任何训练、蒸馏、深度增广或真机部署源码与权重，无实际可运行代码入口。

## 工程实践

| 工程维度 | 论文与仓库核对要点 |
|----------|--------------------|
| **传感器与预处理** | 主平台 **Orbbec Gemini 336L**，跨平台 **Unitree G1 + Intel RealSense D435i**；深度统一裁剪为 `24×32`（`30×40` 去边缘 `(3,3,4,4)`），有效量程 `[0.3, 2.0] m` 归一化到 `[0, 1]`，模拟 `2–4` 帧延迟；真机机载 **50 Hz** 推理无微调。 |
| **策略网络结构（Tables IX–X）** | Teacher 高程编码器 `Linear(693→512→256→128)+SiLU`；Student CNN `Conv2d(1→32→64→128, k=3, s=2, p=1)+SiLU → Flatten(1536) → Linear(128)`；拼接 `96` 维本体得 `224` 维 → 1 层 `GRU(256)` → Actor MLP `256→512→256→128→29`（29 维关节目标；Student 部署恒定 std `0.1`）。 |
| **蒸馏超参数（Table XII）** | `800` steps/env/iter × `4000` iterations；OneCycle 学习率（初值 `1e-3`，`div_factor=10.0`，`final_div_factor=50.0`）；梯度累积 `10` 步、max grad norm `1.0`；EMA 衰减 `0.997`；行为损失权重 `1.0`，`λ_denoise = λ_kl = 0.1`。 |
| **RDT-Bench 评测协议（Tables XIII–XIV）** | 采集约 `2` 小时、约 `200,000` 帧真机 `24×32` 深度（90%/10% 划分）训练 CycleGAN（ResNet-9 + 70×70 PatchGAN + InstanceNorm，200 epoch）；仅在评测期（4 地形 × 1024 并行环境 × 100 ep）注入真实风格噪声，Sim→Real FID 由 `67.2` 降至 `23.4`（SSIM `0.89`）。 |
| **开源与复现边界** | 截至 2026-12-07，官方仓库仅占位 `README.md`（**未发布源码与权重**）；工程复现需依据论文 Table II/III/IX–XV 自建多地形课程仿真、立体渲染管线及多头 Critic/AMP 训练栈。 |

## 实验与评测（索引）

| 维度 | 论文报告要点 |
|------|----------------|
| RDT-Bench 平均（Table IV） | **98.9% SR**，**27.7×10¹ W**，**5.8% PDR**（5 随机种子均值；对比基线均在同一 CycleGAN 评测器下测试） |
| vs Humanoid Parkour [60] | **+27.9% SR**（98.9% vs 71.0%），**−25.1% PDR**（5.8% vs 30.9%） |
| vs Single Critic/Disc.（Table VI） | 总平均 **+16.9% SR**，**−15.0% PDR**；分地形提升：楼梯 +14.9%、沟壑 +15.5%、平台 +22.1% SR |
| 增广消融（Table V） | 去 Stereo Fusion **−8.5% SR**（90.4%）；去 Depth-Dependent Noise **−6.8%**；去 Calibration **−4.4%** |
| 蒸馏消融（Table VII） | 去 $\mathcal{L}_{denoise}$ **−5.5% SR**（93.4%）；去 $\mathcal{L}_{kl}$ **−2.8%**（96.1%）；BC only **−12.9%**（86.0%） |
| 真机总成功率（Table VIII） | **97.8%**（88/90，每场景 15 trial）；长楼梯 **30+ 级 100%**，平台上下 **100%**，宽沟（>45 cm）**100%** |
| 下楼弱点（Table VIII） | **86.7%**（13/15，重力放大 + 台阶边缘遮挡立体伪影） |
| 跨平台（Appendix E，Table XVI） | **Unitree G1 + Intel RealSense D435i** 户外上楼 **15/15（100.0%）**，零样本无平台微调 |
| 控制频率 | 机载 **50 Hz**，无实机微调 |

## 结论

**人形端到端深度 locomotion 的主战场是立体深度传感器伪影本身：8 步增广 + 多 critic/discriminator 特权 RL + vision-aware DAgger，才能同时吃下长楼梯与极端跑酷。**

1. **先把深度噪声建模做对** — RDT-Bench 平均 98.9% SR、5.8% PDR；相对 Humanoid Parkour Learning +27.9% SR、−25.1% PDR；去 Stereo Fusion 单项 −8.5% SR。
2. **多地形用多 value/风格头，不是多策略** — K=3 critic + K=3 AMP discriminator，相对 Single Critic/Disc. +16.9% SR；仍是单 actor。
3. **特权 height → 增广深度必须 DAgger** — 直接深度 RL 的 PDR 达 58.1%；仅 BC 86.0% SR（相对完整蒸馏 −12.9%）；去噪一致性再贡献 −5.5% 量级。
4. **真机零样本可读** — 定制人形 88/90（97.8%），长楼梯 30+ 级 100%；下楼较弱 86.7%（重力放大 + 台阶边缘立体伪影）。
5. **与 SSR / PHP 分清主线** — SSR 偏单阶段想象落脚与户外长程；PHP 偏多技能链；本文偏立体深度 sim2real 与跑酷+精细楼梯组合。

## 与其他工作对比

| 路线 | 感知 | 噪声 / 迁移 | 多地形学习 | 阶段 | 精细楼梯 | 极端跑酷 |
|------|------|-------------|------------|------|----------|----------|
| **Now You See That** | **24×32 深度** | **8 步立体增广 + 去噪蒸馏** | **多 critic + 多 disc** | **特权 height → 深度 DAgger** | **✓ 双向长程** | **✓** |
| [SSR](./paper-ssr-humanoid-open-world-traversal.md) | 36×36 深度 | 标准 DR + Warp 深度 | 分地形 AMP | **单阶段 PPO** | ✓ | 户外长程为主 |
| [CReF](./paper-cref.md) | 64×48 深度 | **训练不注入合成损坏** | 单 critic | **单阶段 PPO**（无蒸馏） | ✓ 实验室楼梯 | 室内 OOD / 反射孔洞 |
| [PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md) | 深度 | 标准 DR | motion matching 多技能 | MM 参考 + 专家 + DAgger | ✓ | ✓ 技能链 |
| [Humanoid Parkour Learning](./paper-notebook-humanoid-parkour-learning.md) | 端到端深度 | Moderate DR | 单策略 | 直接/标准管线 | ✗ | ✓ |
| [Extreme Parkour](./extreme-parkour.md) | 四足深度 | scandots 蒸馏 | 单策略 | 两阶段 DAgger | ✗ | ✓ |

## 局限与风险

- **下楼显著弱于上楼（Sec. V）：** 下楼成功率仅 **86.7%（13/15）**；物理上重力会把微小步态误差放大为不可逆的前冲动量，几何上目标落脚点被当前台阶边缘部分遮挡，恰恰落在立体匹配孔洞/伪影最高发区。作者指出未来需近场更高分辨率深度或预测性落脚策略。
- **跨平台验证仅覆盖单一地形（Appendix E）：** Unitree G1 + RealSense D435i 的 15/15 零样本结果目前仅测了户外上楼，尚未覆盖沟壑、高台与下楼场景，全地形跨形态泛化尚待补充。
- **官方训练代码与权重未开源：** GitHub 仓库截至 2026-12-07 仍仅含 README 与论文引用，且主实验基于定制 29-DoF 人形，直接复现需自行搭建物理与双目仿真管线。
- **低分辨率近距盲区：** 深度裁剪在 $24\times32$ 与 $[0.3, 2.0]\text{ m}$，近距离小尺度障碍或 $0.3\text{ m}$ 以内落脚特征受分辨率与最小测距限制。

### 常见误区辨析

1. **「增广 = 普通 DR」** — 本文重点是 **传感器物理与立体几何伪影**，不是只随机化地面摩擦；RDT-Bench 专为 **感知迁移** 设计。
2. **「多 critic = 多策略」** — 仍是 **单 actor 统一策略**；分地形的是 **价值与风格判别**，不是技能切换专家库（对照 [PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)）。
3. **「端到端 = 单阶段 RL」** — 部署端到端，但训练依赖 **特权 height teacher**；直接深度 RL 在 RDT-Bench 上仅 54.0% SR、PDR 高达 58.1%（Table IV）。
4. **与 [SSR](./paper-ssr-humanoid-open-world-traversal.md) 混淆** — SSR 强调 **单阶段想象落脚点 + 对称增广 + 户外 1.3 km**；Now You See That 强调 **深度噪声建模 + 特权蒸馏 + 多 critic**，更贴近 **立体深度 sim2real** 与 **跑酷+精细楼梯** 组合。

## 关联页面

- 任务挂接：[stair-obstacle-perceptive-locomotion.md](../tasks/stair-obstacle-perceptive-locomotion.md)、[humanoid-locomotion.md](../tasks/humanoid-locomotion.md)、[locomotion.md](../tasks/locomotion.md)
- 方法与概念：[dagger.md](../methods/dagger.md)、[reinforcement-learning.md](../methods/reinforcement-learning.md)、[amp-reward.md](../methods/amp-reward.md)、[privileged-training.md](../concepts/privileged-training.md)、[domain-randomization.md](../concepts/domain-randomization.md)、[sim2real.md](../concepts/sim2real.md)、[terrain-adaptation.md](../concepts/terrain-adaptation.md)
- 平台：[unitree-g1.md](./unitree-g1.md)（Appendix E 跨平台验证）
- 同赛道对照：[SSR](./paper-ssr-humanoid-open-world-traversal.md)、[CReF](./paper-cref.md)、[PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)、[Humanoid Parkour Learning](./paper-notebook-humanoid-parkour-learning.md)、[Extreme Parkour](./extreme-parkour.md)、[EATR-Stereo](./paper-eatr-stereo.md)

## 参考来源

- [now_you_see_that_arxiv_2602_06382.md](../../sources/papers/now_you_see_that_arxiv_2602_06382.md) — `arXiv:2602.06382v2` 论文全文编译摘录（含附录网络/超参/CycleGAN/跨平台明细）
- [now-you-see-that-github-io.md](../../sources/sites/now-you-see-that-github-io.md) — 项目页结构与 demo 索引
- [now_you_see_that.md](../../sources/repos/now_you_see_that.md) — 官方 GitHub README 与外链
- 论文 PDF（v2）：<https://arxiv.org/pdf/2602.06382>
- 深读笔记（姊妹仓）：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/05_Locomotion/Now_You_See_That_Learning_End-to-End_Humanoid_Locomotion_from_Raw_Pixels/Now_You_See_That_Learning_End-to-End_Humanoid_Locomotion_from_Raw_Pixels.html>

## 推荐继续阅读

- [项目页实机视频](https://hellod035.github.io/Now_You_See_That/)（Wild Parkour、上下楼梯、垫脚石、平衡恢复）
- [GitHub 仓库](https://github.com/Hellod035/Now_You_See_That)（Citation、视频链接；代码待发布）
- [YouTube 短视频](https://youtube.com/shorts/hC3Otwjjil8)
