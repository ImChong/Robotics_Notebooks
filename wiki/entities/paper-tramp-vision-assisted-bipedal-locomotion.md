---
type: entity
tags: [paper, humanoid, locomotion, perceptive-locomotion, depth, amp, motion-prior, mixture-of-experts, single-stage-rl, sim2real, sjtu, ieee-ral]
status: complete
updated: 2026-12-12
original: ../../sources/papers/next200-health-20261212-002-tramp.md
doi: "10.1109/LRA.2026.3707326"
venue: "IEEE RA-L 2026"
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../tasks/locomotion.md
  - ../concepts/terrain-adaptation.md
  - ../concepts/privileged-training.md
  - ../methods/amp-reward.md
  - ../methods/reinforcement-learning.md
  - ./paper-amp-survey-08-more.md
  - ./paper-motion-cerebellum-t-gmp.md
  - ./paper-cref.md
  - ./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md
  - ./paper-parkourformer.md
  - ./paper-cmoe.md
sources:
  - ../../sources/papers/next200-health-20261212-002-tramp.md
  - ../../sources/papers/tramp_vision_assisted_bipedal_locomotion_ieee_lra_2026.md
  - ../../sources/sites/tramp-researchgate-publication.md
summary: "TRAMP（SJTU，IEEE RA-L 2026）：单阶段视觉辅助人形 RL——层次特征提取 + MoE actor + 平地/楼梯地形相关 AMP；机载本体与低成本深度；真机验证坡/楼梯/高台/宽沟与户外杂乱场景；代码未开源。"
---

# TRAMP：地形相关对抗运动先验的视觉辅助双足行走

**TRAMP**（*Vision-Assisted Bipedal Locomotion on Challenging Terrains via Terrain-Related Adversarial Motion Priors*，上海交通大学，[IEEE RA-L 2026](https://doi.org/10.1109/LRA.2026.3707326)；[ResearchGate 全文入口](https://www.researchgate.net/publication/408100590_Vision-Assisted_Bipedal_Locomotion_on_Challenging_Terrains_via_Terrain-Related_Adversarial_Motion_Priors)）提出**轻量单阶段**强化学习框架：在**仅机载本体 + 低成本深度**条件下，用**层次特征提取器**压缩动力学与地形上下文，经 **MoE actor** 做地形感知行为调制，并以**平地与楼梯**行走示范构造**地形相关对抗运动先验（terrain-related AMP）**，在统一策略内兼顾穿越性与步态自然性。

## 一句话定义

**不靠显式高程图管线或多阶段 teacher–student，而是用「层次潜特征 + MoE 调制 + 双地形示范的 AMP」在单阶段 RL 里同时学深度感知与地形相容步态。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TRAMP | Terrain-Related Adversarial Motion Priors | 本库简称；论文全名中的核心方法 |
| AMP | Adversarial Motion Prior | 判别器约束状态转移接近专家运动分布 |
| MoE | Mixture-of-Experts | 门控组合多专家子网络，做地形感知行为调制 |
| RL | Reinforcement Learning | 单阶段 PPO on-policy 训练 |
| PPO | Proximal Policy Optimization | 人形 locomotion 常用底层优化器 |
| RA-L | IEEE Robotics and Automation Letters | 发表期刊 |
| SJTU | Shanghai Jiao Tong University | 上海交通大学 |

## 为什么重要

- **单阶段 vs 多阶段感知栈：** 相对 [MoRE](./paper-amp-survey-08-more.md)（先深度 base 再叠 AMP+MoE）、[DPL](./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md)（重建模块 + 多教师蒸馏），TRAMP 把感知、地形调制与风格先验压进**一条 RL 训练链**，降低管线维护成本。
- **地形相关 AMP 的示范设计：** 正文用**平地 + 楼梯**两类示范构造先验，而非单一参考轨迹或全地形混合判别器——与 [T-GMP](./paper-motion-cerebellum-t-gmp.md) 的 CVAE 生成式多地形流形、[ParkourFormer](./paper-parkourformer.md) 的未来步 AMP 监督形成不同技术路线。
- **MoE 用于地形行为调制：** 与 [CMoE](./paper-cmoe.md) 等「对比学习防 MoE 塌缩」同期工作对照；TRAMP 强调**层次特征 → MoE actor** 与 AMP 的联合，而非分阶段 gait/terrain 分支。
- **工程传感器栈克制：** 明确只要**低成本深度**而非 RGB-D/LiDAR 高程图，适合算力与硬件预算受限的双足平台部署。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 上海交通大学（SJTU），机械工程学院 |
| **作者** | Yunpeng Liang、Kaiqi Yang、Zhenyu Fang、Yanzheng Zhao、Weixin Yan |
| **发表** | IEEE RA-L Vol. 11 No. 8, pp. 9622–9629；online 2026-06-25 |
| **DOI** | [10.1109/LRA.2026.3707326](https://doi.org/10.1109/LRA.2026.3707326) |
| **资助** | Mscape Technology Co. Ltd（Crossref） |
| **感知** | 机载本体 + **低成本深度**（分辨率/频率等 **需读 PDF**） |
| **平台** | Unitree G1；训练在 Isaac Lab 仿真中进行 |
| **验证地形** | 坡道、楼梯、高台、宽沟；户外杂乱场景 |
| **开源** | **确认未开源**（截至 2026-08-20）：无项目页/官方仓；全文见 ResearchGate |

## 流程总览

```mermaid
flowchart TB
  subgraph obs [机载观测]
    prop["本体历史<br/>关节·IMU·命令等"]
    depth["低成本深度图"]
  end
  subgraph enc [层次特征提取]
    hier["Hierarchical feature extractor"]
    zdyn["动力学潜表示"]
    zterr["地形上下文潜表示"]
    prop --> hier
    depth --> hier
    hier --> zdyn
    hier --> zterr
  end
  subgraph actor [MoE Actor]
    gate["门控网络"]
    ex1["Expert 1"]
    ex2["Expert 2"]
    exN["Expert N"]
    act["关节目标 / 残差动作"]
    zdyn --> gate
    zterr --> gate
    gate --> ex1 & ex2 & exN --> act
  end
  subgraph amp [地形相关 AMP]
    demo_flat["平地行走示范"]
    demo_stair["楼梯行走示范"]
    disc["判别器 D"]
    rstyle["风格奖励 r_amp"]
    demo_flat --> disc
    demo_stair --> disc
    act --> disc --> rstyle
  end
  subgraph rl [单阶段 RL]
    rtask["任务奖励<br/>速度·平衡·接触等"]
    ppo["PPO 联合优化"]
    rtask --> ppo
    rstyle --> ppo
    act --> ppo
  end
  subgraph deploy [真机]
    robot["人形机器人<br/>坡/楼梯/高台/沟/户外"]
    act --> robot
  end
```

> 图示据正文 Fig. 2；四个专家的门控分工是行为差异，不是四种地形一对一硬编码。

## 核心原理（归纳）

### 1）层次特征提取

- **输入：** 本体序列 + 深度帧。
- **输出：** 紧凑潜变量，分别承载**机器人动力学**与**地形上下文**（摘要表述为 compact latent representations）。
- **意图：** 避免把高程图重建或几何辅助损失当作必需中间层，让策略直接从「动力学–地形」联合潜空间做决策。

### 2）MoE actor 与地形行为调制

- 门控网络根据潜表示在多个 expert 间分配权重，使不同地形/接触模式激活不同子策略。
- 与「单 MLP + 大深度 CNN」相比，MoE 提供**显式分工**接口，缓解多地形梯度干扰（正文 Fig. 6 分析四个专家的门控权重）。

### 3）地形相关对抗运动先验

- **示范来源：** **平地**与**楼梯**两类 locomotion 数据（AMASS 动作经 GMR 重定向，总长约 30 秒）。
- **作用：** 在统一策略内鼓励**地形相容**的运动模式，而非用单一风格判别器约束所有场景。
- **与标准 AMP 的差异：** 「terrain-related」指示范组成：同一个 MLP 判别器比较两帧相邻动作状态，不是按地形 ID 切换判别器。

### 4）训练与部署立场

- **单阶段：** 不依赖「先盲走再蒸馏深度」或「先重建再高程策略」的常见两阶段拆分。
- **评测要分开读：** 仿真表评估通过率、足部穿透和功率；真机零样本有独立试验，不能将仿真指标混入真机。

## 源码运行时序图

**不适用**（截至 2026-08-20：无官方可运行代码仓或 README 训练入口）。若作者后续发布仓库，应按 `sources/repos/` 与 README 补 `sequenceDiagram`。

## 工程实践（读法）

| 主题 | 建议 |
|------|------|
| 何时参考 TRAMP | 需要**单阶段**深度人形行走，且愿用 **AMP + MoE** 而非高程图/多教师管线 |
| 与 MoRE 选型 | MoRE 两阶段 + gait command + 多判别器；TRAMP 单阶段 + 双地形示范 AMP —— 训练复杂度 vs 步态切换能力 trade-off |
| 与 T-GMP 选型 | T-GMP 用 CVAE 生成地形条件流形；TRAMP 用更简单「平地/楼梯示范 + 地形相关 AMP」 |
| 复现前置 | 全文 PDF（ResearchGate / IEEE）；确认仿真器、深度相机型号、MoE/AMP 超参与示范数据采集流程 |
| 部署注意 | 低成本深度意味着域隙与噪声更敏感；仿真机械功率与实机整机耗电不是同一指标 |

## 局限与风险

- **正文限制：** 对支柱般离散的落脚面，作者认为需要更细的几何信息；室内三种标准化测试不能代表该类地形。
- **开源状态：** 无代码/权重；工程复现只能自研或等待作者发布。
- **本体边界：** 原文真机是 Unitree G1，不能直接推断 Oli 或自研双足的部署结果。
- **示范覆盖：** 仅明确平地 + 楼梯示范；高台、宽沟和户外是不同验证场景，不能反推这些场景具有对应示范。
- **与 T-GMP 勿混淆：** 同为「地形 + AMP」主题，但机构、方法与发表载体均不同（HIT/Leju arXiv vs SJTU RA-L）。

## 实验与评测

- §IV-B 的仿真结果将成功率、足部穿透概率和机械功率分开；移除 TR-AMP 后，上下楼梯功耗和足部穿透指标恶化。
- §IV-C 的标准化 G1 室内试验：15 cm 高／30 cm 深楼梯完整往返、30 cm 高台、70 cm 间隙，作者报告三项均 20/20。户外 30° 坡、43 cm 高台和 46 级楼梯为不同场景，不外推为相同的 20 次测试。
- §IV-A 分开列出近 10 Hz 深度、50 Hz 策略与 500 Hz PD 环；频率不等于端到端延迟。

## 结论

**TRAMP 的价值在于把「视觉感知 + 地形行为分工 + 风格先验」焊进单阶段 RL，用双地形 AMP 示范替代更重的几何中间表示或多阶段蒸馏。**

- 若你的瓶颈是**管线阶段过多**，应优先对照 TRAMP 的单阶段设计与 [MoRE](./paper-amp-survey-08-more.md)/[DPL](./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) 的多模块方案。
- **MoE + 层次潜特征**是两件套；Fig. 6 报告各专家软门控激活，激活场景存在重叠。
- **平地/楼梯双示范 AMP** 是差异化假设：比「单参考 AMP」更贴楼梯，又比「每地形一判别器」更轻；原文另外报告高台与宽沟试验，但并未以这些场景扩展示范覆盖。
- 传感器侧押注**低成本深度**，适合预算型双足，但域随机化/延迟标定细节决定 sim2real。
- **截至入库日未开源**；选型时按 IEEE RA-L + ResearchGate 全文评估，勿假设有官方复现仓。
- 与 [T-GMP](./paper-motion-cerebellum-t-gmp.md) 并列阅读可看清「生成式地形流形」vs「判别式双示范先验」两条路。

## 与其他工作对比

> 说明：下表比较技术定位。跨论文评测协议不同，不作为性能排名。

| 对照方法 | 训练阶段与感知管线 | 地形调度与风格先验机制 | 与 TRAMP 的定位差异 |
|------|------|------|------|
| **TRAMP（本文）** | 单阶段 RL；机载本体 + 低成本深度 → 层次特征提取 | **MoE actor** + 平地/楼梯双示范 **地形相关 AMP** | 把深度感知、地形行为分工与风格先验压进单条 RL 链，不显式重建高程图 |
| [MoRE](./paper-amp-survey-08-more.md) | 两阶段（先深度 base，再叠 AMP + MoE） | Gait command + 多判别器 AMP + 残差专家 MoE | 多阶段与多判别器提供显式步态切换能力，但训练与管线维护复杂度高于 TRAMP 单阶段方案 |
| [DPL](./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) | 多阶段：深度→高程重建模块 + 多教师蒸馏 | 显式高程图中间表示 | TRAMP 跳过显式高程重建与多教师蒸馏，直接由层次特征提取器输出动力学与地形潜表示 |
| [T-GMP](./paper-motion-cerebellum-t-gmp.md) | 生成式先验驱动多地形控制 | CVAE 生成式多地形运动流形 | 与 TRAMP 的判别式「平地/楼梯示范 + 地形相关 AMP」形成生成式 vs 判别式两条先验路线 |
| [CReF](./paper-cref.md) | 单阶段视觉感知 locomotion | 深度交叉注意力机制 | 同为单阶段深度路线，TRAMP 额外结合层次潜特征、MoE 门控调制与 AMP 风格约束 |
| [CMoE](./paper-cmoe.md) / [ParkourFormer](./paper-parkourformer.md) | 地形感知 MoE / 未来步先验控制 | 对比学习防 MoE 塌缩 / 未来步 AMP 监督 | CMoE 侧重对比学习防专家塌缩与 gait/terrain 分支；ParkourFormer 侧重未来步 AMP 监督；TRAMP 主打层次特征 → MoE + 双地形 AMP 联合训练 |

## 关联页面

- 任务索引：[楼梯/障碍感知 locomotion](../tasks/stair-obstacle-perceptive-locomotion.md)、[Humanoid Locomotion](../tasks/humanoid-locomotion.md)
- 方法：[AMP 奖励](../methods/amp-reward.md)、[强化学习](../methods/reinforcement-learning.md)
- 对照实体：[MoRE](./paper-amp-survey-08-more.md)、[T-GMP](./paper-motion-cerebellum-t-gmp.md)、[CReF](./paper-cref.md)、[ParkourFormer](./paper-parkourformer.md)

## 参考来源

- [一手资料核对归档](../../sources/papers/next200-health-20261212-002-tramp.md)

- [tramp_vision_assisted_bipedal_locomotion_ieee_lra_2026.md](../../sources/papers/tramp_vision_assisted_bipedal_locomotion_ieee_lra_2026.md)
- [tramp-researchgate-publication.md](../../sources/sites/tramp-researchgate-publication.md)

## 推荐继续阅读

- Liang et al., *Vision-Assisted Bipedal Locomotion on Challenging Terrains via Terrain-Related Adversarial Motion Priors*, IEEE RA-L, 2026 — <https://doi.org/10.1109/LRA.2026.3707326>
- Escontrela et al., *Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions*, IROS 2022 — AMP 基础
- Wang et al., *MoRE: Mixture of Residual Experts for Humanoid Lifelike Gaits on Complex Terrains* — 两阶段深度 + MoE + 多判别器 AMP 对照
