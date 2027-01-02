---
type: method
tags: [il, diffusion, manipulation, generative-model]
status: complete
original:
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
summary: "Diffusion Policy 用多步去噪生成动作序列，擅长处理多模态和长时序的机器人操作行为。"
updated: 2027-01-02
related:
  - ../entities/paper-diver.md
  - ../entities/paper-score-smoothing-diffusion-generalization.md
  - ../entities/paper-flow-grpo.md
  - ../overview/ai-architecture-map.md
  - ../concepts/diffusion-transformer.md
  - ../concepts/diffusion-model.md
  - ../entities/paper-scaledp-scaling-diffusion-transformer-policy.md
  - ../entities/paper-robotic-dit-ingredients-dit-block-policy.md
  - ../entities/paper-robofft.md
  - ../entities/paper-mate-asynchronous-multirate-diffusion.md
---

# Diffusion Policy

在线强化学习微调生成式动作策略的实例见 [RoboFFT](../entities/paper-robofft.md)：它复用扩散去噪目标估计 PPO 所需的替代策略比率。

**Diffusion Policy**：将扩散生成模型（Diffusion Model）用于机器人模仿学习，通过逆扩散过程从噪声中生成动作序列的策略学习方法。

## 一句话定义

把"生成图片"的扩散模型换成"生成动作"——**不是直接预测下一个动作，而是通过多步去噪过程，从高斯噪声中逐步生成一个动作序列。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DP | Diffusion Policy | 用扩散模型生成动作序列的 IL 方法 |
| IL | Imitation Learning | 从示教学习，DP 是其生成式分支 |
| BC | Behavior Cloning | 确定性回归对照基线 |
| ACT | Action Chunking Transformer | 常与 DP 并列的序列动作预测架构 |
| Sim2Real | Simulation to Real | 操作策略迁移真机的后续阶段 |

## 为什么重要

传统模仿学习（BC）的核心问题是**多模态动作分布**：
- 同一个状态下，专家可能有多种合理做法（比如绕左边或绕右边）
- BC 用 MSE 或 NLL 直接回归时，容易学出各种动作的"平均"，变成没有意义的中间动作
- Diffusion Policy 通过扩散过程，天然支持多模态分布的表达

这使得它在操作类任务中大幅超越了传统 BC：
- 更鲁棒的接触处理
- 更灵活的技能组合
- 在 long-horizon 操作任务中保持高成功率

## 主要技术路线

```mermaid
flowchart LR
  O["观测历史 s (图像 + 本体位姿)"] --> N["迭代逆扩散去噪<br/>(UNet / DiT + DDPM/DDIM)"]
  Z["高斯白噪声 x_K ~ N(0, I)"] --> N
  N -->|"输出未来 T_p 步动作块"| R["Receding-Horizon 滚动执行<br/>(仅执行前 T_e 步并重规划)"]
  R -->|"新观测状态"| O
```

### 扩散过程（Diffusion Process）

扩散模型分两个过程：

**正向过程（加噪声）：**

$$q(x_k | x_{k-1}) = \mathcal{N}(x_k; \sqrt{1-\beta_k} x_{k-1}, \beta_k I)$$

从真实动作 $x_0$ 出发，逐步加噪声，到 $x_K \sim \mathcal{N}(0, I)$（纯噪声）。

**逆向过程（去噪声，即推理时）：**

$$p_\theta(x_{k-1} | x_k, s) = \mathcal{N}(x_{k-1}; \mu_\theta(x_k, k, s), \Sigma_k)$$

从纯噪声 $x_K$ 出发，通过神经网络预测噪声，逐步去噪，得到动作 $x_0$。

**$s$** 是当前观测（图像、关节状态、位姿等），作为条件输入。

### 为什么能处理多模态

不同于 BC 直接预测均值，扩散过程是一个**概率生成过程**，可以从同一个状态条件下采样到多种合理动作——自然地覆盖多模态分布。

### 动作块（Action Chunk）预测

Diffusion Policy 通常预测一段动作序列（Action Chunk），而不是单步动作：
- 减少高频动作的抖动
- 使策略能做更长时间的协调规划
- 典型长度：16～32 步

### 滚动执行（Receding Horizon）

原论文把 **receding-horizon control** 写进部署设计：一次去噪得到长度 \(T_p\) 的 chunk，**只执行前 \(T_e\) 步**（\(T_e < T_p\)），再用新观测 **重新预测** 下一段；未执行后缀 **丢弃**，而非与下一 chunk 融合。这与 ACT 默认的 **Temporal Ensembling**（每步重叠预测 + 加权平均） **不是同一执行协议**。机制对照见 [滚动预测执行](../concepts/receding-horizon-policy-execution.md)。

**流匹配在线强化学习扩展：** [Flow-GRPO](../entities/paper-flow-grpo.md)（NeurIPS 2025）通过 ODE→SDE 的随机转移和 GRPO 的组内相对优势，为 flow matching 生成器提供在线 reward 优化接口；原论文验证的是**文本生成图像**，并非机器人 Diffusion Policy 或 VLA 的真机效果。

## 两种主要实现变体

### DDPM（基于 UNet 的扩散策略）
- 噪声预测器使用 UNet 架构
- 支持图像观测（视觉策略）
- DDPM 通常需多步去噪（常见配置约 100 步）；实际延迟取决于采样步数、模型规模与运行硬件
- 适合离线桌面操作任务

### DDIM + Transformer 变体
- 改用 Transformer 做噪声预测
- 支持 DDIM 加速（10 步以内可完成推理）
- 速度更快，适合实时控制

## 和传统 BC 的对比

| | Behavior Cloning | Diffusion Policy |
|--|---------|---------|
| 多模态 | ❌ 均值化，无法表达 | ✅ 天然支持 |
| 接触丰富任务 | ❌ 容易失败 | ✅ 显著更好 |
| 训练速度 | 快 | 较慢（需要扩散步骤） |
| 推理计算 | BC 单次前向 | DP 多步去噪，可用 DDIM 等减少采样步数 |
| 实现复杂度 | 简单 | 较高 |

## 在机器人中的应用场景

### 1. 桌面操作（Tabletop Manipulation）
- 抓取、放置、折叠、插入等精细操作
- 论文中常见 benchmark：Push-T、Robomimic、RoboAgent

### 2. 双手操作 / 全身操作
- 人形机器人上肢操作任务
- 配合力控或阻抗控制的混合策略
- [SPD](../entities/paper-spd.md) 用 222M 扩散 Transformer 在 56-DoF 双臂灵巧手上做仿真预训练：无语言条件、靠 visuomotor 历史；真机五项接触任务均胜过从零 BC

### 3. 技能组合（Skill Composition）
- 多技能 diffusion 模型的条件切换
- 配合语言或任务描述做 conditioning

## 常见挑战

### 推理速度
标准 DDPM 推理需要 100 步，在 50Hz 控制频率下不可行。
解决方案：DDIM（10 步以内）、Consistency Models、Flow Matching。

**免训练缓存加速（Muninn，RSS 2026）**：[Muninn](../entities/paper-muninn-trajectory-diffusion-acceleration.md) 把逐步 denoiser 当作可预算复用：用廉价 **probe** + 采样器 **解析灵敏度** 经 conformal 标定，在可证轨迹偏离界下跳过冗余 forward；论文在 RLBench / Meta-World / DP3 上报告约 **40%** 推理延迟下降且成功率接近 Full，且可与蒸馏少步模型叠加。

**频率自适应力反馈（FA-RDP，2026）**：[FA-RDP](../entities/paper-fa-rdp.md) 指出接触丰富任务上固定推理频率会在「接触前多模态」与「接触后力反应」之间折中；用多模态指示器在 **10 Hz 多步 DDIM** 与 **30 Hz 流形一致性蒸馏一步采样** 间切换，Flexiv 三任务真机平均 **81.7%**（代码 coming soon）。

### Sim2Real 挑战
扩散策略对观测分布非常敏感，从仿真迁移到真实时视觉 gap 尤为明显。
常见做法：真实数据微调、领域随机化、sim2real 感知适配。

### 数据需求
比 BC 需要更多、更高质量的演示数据，数据多样性对多模态表达至关重要。

## 核心原理

据原论文（Chi et al.）：策略建模为以观测 $O_t$ 为条件的动作 DDPM $p(A_t\mid O_t)$，视觉特征只算一次、不进入去噪输出，使多步去噪的实时推理可行；闭环执行采用观测 $T_o$ 步、预测 $T_p$ 步、执行 $T_a$ 步后重规划的 receding horizon。去噪网络有 CNN（FiLM 条件化，开箱即用，但对高频陡变动作偏平滑）与 Transformer（高频任务更好但对超参敏感）两种，作者建议先用 CNN 版。相对 IBC，扩散学的是能量梯度，无需负采样，训练稳定。详见上文「主要技术路线」。

## 工程实践

- **异步多速率策略组合**：参见 [MATE（原 LAG-Fusion）](../entities/paper-mate-asynchronous-multirate-diffusion.md)（arXiv:2607.17257v2）：将独立训练的视觉 5 Hz 与力反馈 25 Hz 扩散策略在推理时通过动作时域重叠、参考帧重映射和去噪指导融合组合；代码截至 2026-11-10 仍待发布。


以下均来自原论文实验与附录：
- **动作空间**：位置控制明显优于速度控制（多模态更显著、复合误差更小）；旋转用 6D 表示。
- **归一化**：动作逐维缩放到 [-1, 1]（DDPM 每步裁剪到该区间）。
- **窗口超参**：常用 $T_o=2$、$T_a=8$、$T_p=16$；动作执行窗口过长会降低反应速度，8 步对多数任务最优。
- **视觉编码器**：端到端训练的 ResNet-18（GroupNorm）最稳；冻结预训练编码器效果差，以策略网络 1/10 学习率微调最好（CLIP ViT-B/16 在 Square 上 98%）。
- **推理**：训练 100 步、DDIM 推理 10 步，RTX 3080 约 0.1 s；仿真延迟至多 4 步仍保持峰值性能。
- **真机**：UR5 上 Push-T 成功 95%（最强 IBC 0%、LSTM-GMM 20%），翻马克杯 90%，双臂叠衬衫 / 铺垫子 75%、打蛋器 55%。

## 局限

- 继承行为克隆对示范数据量与质量的依赖（作者所述），不能利用次优或负样本；可考虑结合 RL。
- 计算成本与单次决策耗时均大于 LSTM-GMM 等简单方法，高频控制任务可能不够，需 DDIM、一致性模型等加速。
- Transformer 版对超参（注意力 dropout、权重衰减、层数）敏感；双臂任务的失败多在初始抓取与无法自行收尾。
- 上述数值均为论文自报、特定硬件与任务下的结果；推广到其他本体属推断。

## 参考来源

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (2023) — Diffusion Policy 原论文
- **原文通读档案：** [sources/papers/diffusion_policy_reading_arxiv_2303_04137.md](../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md) — arXiv:2303.04137 v5 全文通读（含附录）
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT, 2023) — 操作任务 IL 代表（动作块预测）
- [Diffusion Policy 项目主页](https://diffusion-policy.cs.columbia.edu/)
- **ingest 档案：** [sources/papers/diffusion_and_gen.md](../../sources/papers/diffusion_and_gen.md) — Chi 2023 / π₀ / BESO / ACT / Consistency Policy
- **ingest 档案：** [sources/papers/defi_arxiv_2604_16391.md](../../sources/papers/defi_arxiv_2604_16391.md) — DeFI：GFDM 前向 + GIDM 逆动力学解耦预训练后再用扩散适配器端到端耦合微调
- **ingest 档案：** [sources/papers/bifrost_umi_arxiv_2605_03452.md](../../sources/papers/bifrost_umi_arxiv_2605_03452.md) — BifrostUMI：全身 47-D 稀疏关键点 + DINOv2 条件的扩散高层（arXiv:2605.03452）
- **ingest 档案：** [sources/papers/muninn_arxiv_2605_09999.md](../../sources/papers/muninn_arxiv_2605_09999.md) — Muninn：免训练轨迹扩散缓存包装器，visuomotor DP 推理加速与可证偏差预算（RSS 2026）
- **ingest 档案：** [sources/papers/refine_dp_arxiv_2603_13707.md](../../sources/papers/refine_dp_arxiv_2603_13707.md) — REFINE-DP：人形 loco-manip DP+RL 联合微调（arXiv:2603.13707）
- **ingest 档案：** [sources/papers/fa_rdp_arxiv_2607_28596.md](../../sources/papers/fa_rdp_arxiv_2607_28596.md) — FA-RDP：频率自适应视觉–力反应扩散（arXiv:2607.28596）
- **讲者坐标：** [sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md](../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md) — Levine @ Simons 2026：扩散/flow → 长 action chunk → IL 与 offline RL（官方 abstract）
- **ingest 档案：** [sources/papers/spd_corl_2026.md](../../sources/papers/spd_corl_2026.md) — SPD：历史条件 DiT + 仿真预训练（CoRL 2026）

## 关联页面

- [Score Smoothing：扩散模型泛化](../entities/paper-score-smoothing-diffusion-generalization.md) — 低噪声权重支配、平滑和生成质量的权衡；图像证据不是机器人物理策略评测。

- [L1FT：世界动作模型的单步动作预测](../entities/paper-l1ft.md)：把动作侧去噪步数作为独立变量，避免把更快出图误报成更快出动作。
- [Cardea：按状态调节对未来画面的依赖](../entities/paper-cardea.md)：任务不同、同一任务状态也不同，是否需要未来想象可以作为单独的可测选择。
- [WAIM：跨本体的世界动作图像模型](../entities/paper-waim.md)：跨机器人动作编码不一致，可先对齐空间运动表示，再让各控制头解释成自身命令。
- [EtherWM：分钟级机器人视频世界模型](../entities/paper-etherwm.md)：分钟级画面质量和候选轨迹排序需要两种独立的评测。


- [SuGA](../entities/paper-suga.md)：检查动作去噪各阶段的跨任务干扰，不用总体梯度相似性掩盖局部冲突。

- [Relate2Act](../entities/paper-relate2act.md) 先估计当前命令、关系和物体角色，再用对象几何历史条件化扩散动作头；评测可把换步错误与动作失败分开。

- [WISER-RL](../entities/paper-wiser-rl.md)：从单条人工示范启动，通过外部模型接管补采、冲突样本降权与离线/在线强化学习改进生成策略。

- [AI 架构地图](../overview/ai-architecture-map.md)
- [DiT](../concepts/diffusion-transformer.md)
- [Diffusion Policy 论文实体](../entities/paper-diffusion-policy.md) — arXiv:2303.04137 canonical 节点
- [VLA / 世界模型 14 篇阅读路线](../overview/vla-wm-reading-roadmap-14-papers-technology-map.md)
- [扩散模型（概念）](../concepts/diffusion-model.md) — 通用前向加噪/逆向降噪机制与架构演进
- [Diffusion-based Motion Generation](./diffusion-motion-generation.md) — 扩散模型在移动任务中的应用
- [Imitation Learning](./imitation-learning.md)
- [Inverse Reinforcement Learning](./inverse-reinforcement-learning.md) — 学奖励而非生成动作序列；与扩散 BC 对照
- [Reinforcement Learning](./reinforcement-learning.md)
- [Policy Optimization](./policy-optimization.md)
- [Manipulation](../tasks/manipulation.md)
- [Sim2Real](../concepts/sim2real.md)
- [BifrostUMI（论文实体）](../entities/paper-bifrost-umi.md) — 人形全身 visuomotor 的扩散高层实例
- [DexHoldem](../entities/paper-dexholdem.md) — 真机扑克：DP (DINO) 是最强从零基线（SPSR 26.2%），DP-UNet 接近失败
- [TeleDexter（论文实体）](../entities/paper-teledexter.md) — 灵巧遥操作示范训真机 Diffusion Policy（锤/灯泡/刷）
- [Muninn（论文实体）](../entities/paper-muninn-trajectory-diffusion-acceleration.md) — 扩散策略/轨迹扩散的免训练推理加速与 conformal 偏差证书
- [OAT 有序动作 Tokenization](../entities/paper-oat-ordered-action-tokenization.md)
- [Chronos](../entities/paper-chronos.md) — ALOHA 上相对 diffusion/flow 动作头的二阶加速度桥对照（arXiv:2606.30318）
- [PRISM](../entities/paper-prism.md) — 用因式分解多项式替换线性本体条件，LIBERO 无 force 柔顺（arXiv:2607.23473）
- [REFINE-DP（论文实体）](../entities/paper-loco-manip-161-157-refine-dp.md) — 人形 loco-manip 上 DP 规划器与 RL 跟踪器联合 PPO/DPPO 微调（arXiv:2603.13707）
- [FA-RDP（论文实体）](../entities/paper-fa-rdp.md) — 接触丰富操作上频率自适应视觉–力扩散（arXiv:2607.28596）
- [Why Action Chunking Improves BC](../entities/paper-why-action-chunking-improves-bc.md) — 以 DP 为载体消融 chunk 部署（Delay / RDE）；结论针对机制而非扩散本身
- [Action Chunking](./action-chunking.md) — DP 默认输出动作块时的训练 / 部署读法
- [滚动预测执行（Receding Horizon）](../concepts/receding-horizon-policy-execution.md) — DP 经典 RH vs ACT TE 对照
- [Sergey Levine：表达力更强的连续动作策略](../overview/sergey-levine-diffusion-expressive-policies.md) — Simons 2026 报告：为何生成式动作头抬升 IL / offline RL
- [Seeker](../entities/paper-seeker.md) — 动作监督 ROI 作 DP 输入瓶颈；MimicGen 62.6%、xArm 域内 76.7%（arXiv:2608.13422；已开源）
- [SPD](../entities/paper-spd.md) — 仿真 75 h 预训练的历史条件 DiT；灵巧真机短微调（CoRL 2026）
- [ScaleDP](../entities/paper-scaledp-scaling-diffusion-transformer-policy.md) — DP-T 扩至 1B：AdaLN + unmasking（ICRA 2025；截至入库日无官方代码）
- [DiT-Block Policy（Ingredients）](../entities/paper-robotic-dit-ingredients-dit-block-policy.md) — U-Net 之外如何把扩散 Transformer 训稳：adaLN-Zero + 分相机 ResNet（arXiv:2410.10088；[dit-policy](https://github.com/SudeepDasari/dit-policy) 已开源）
- [REALab 14 篇技术地图（2026）](../overview/realab-14-papers-technology-map-2026.md) — DF-ExpEnse / DICE-RL / GMP 等扩散策略微调与记忆线策展索引
- [Discrete Forcing](../entities/paper-discrete-forcing.md) — 离散 token 定 chunk 粗结构 + 单步连续 flow 精修，2 NFE 的少步动作专家（arXiv:2609.39526；仅 LIBERO 管线开源）
- [PredActor](../entities/paper-predactor.md) — proprio-only joint state–action 扩散 + CG/CFG 引导，G1 机载 50 Hz 全身控制（arXiv:2609.24840；公开 MuJoCo 评测代码与 checkpoint，训练/真机部署未开放）

## 推荐继续阅读

- [机器人论文阅读笔记：iDP3 Generalizable Humanoid Manipulation with 3D Diffusion Policies](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/iDP3_Generalizable_Humanoid_Manipulation_with_3D_Diffusion_Policies/iDP3_Generalizable_Humanoid_Manipulation_with_3D_Diffusion_Policies.html)
- [机器人论文阅读笔记：Diffusion Policy](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/Diffusion_Policy/Diffusion_Policy.html)
- Chi et al., [*Diffusion Policy*](https://arxiv.org/abs/2303.04137) — 原论文
- Zhao et al., [*ACT: Action Chunking with Transformers*](https://arxiv.org/abs/2304.13705) — 动作块预测方法
- Black et al., [*π0: A Vision-Language-Action Flow Model for General Robot Control*](https://www.physicalintelligence.company/blog/pi0) — flow matching 路线

## 一句话记忆

> Diffusion Policy 把扩散生成模型引入模仿学习，天然解决了 BC 无法表达多模态动作分布的问题，是当前操作类任务中最强的 IL 方法之一。

- [DIVER](../entities/paper-diver.md)：条件扩散、多参考轨迹与强化优化，比较多样性和选择结果；公开代码与论文 GRPO 存在差异。
