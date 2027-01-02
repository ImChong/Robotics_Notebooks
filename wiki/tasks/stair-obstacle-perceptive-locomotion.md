---
type: task
tags: [locomotion, stairs, obstacle, perception, blind-locomotion, parkour, humanoid, quadruped, hub]
status: complete
updated: 2027-01-02
related:
  - ../entities/paper-conditional-feasible-motion-families.md
  - ../entities/paper-dots-humanoid-traversal.md
  - ../entities/paper-pact-humanoid-traversal.md
  - ../entities/paper-visir-parkour.md
  - ../entities/paper-terrain-traversal-without-motion-priors.md
  - ../entities/paper-dawn.md
  - ../entities/paper-cref.md
  - ../entities/paper-ame-attention-based-map-encoding.md
  - ../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ../entities/paper-discrete-terrain-minimal-proximity-sensing.md
  - ./locomotion.md
  - ./humanoid-locomotion.md
  - ../concepts/terrain-adaptation.md
  - ../concepts/footstep-planning.md
  - ../concepts/capture-point-dcm.md
  - ../concepts/privileged-training.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../entities/paper-faststair-humanoid-stair-ascent.md
  - ../entities/paper-explicit-stair-geometry-humanoid-locomotion.md
  - ../entities/paper-e-sds-environment-aware-humanoid-locomotion-rl.md
  - ../entities/dreamwaq-plus.md
  - ../entities/extreme-parkour.md
  - ../entities/paper-vision-locomotion-egocentric.md
  - ../entities/paper-swap-parkour.md
  - ../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ../entities/paper-light-loco-parkour.md
  - ../entities/paper-parkourformer.md
  - ../entities/paper-deep-whole-body-parkour.md
  - ../entities/paper-fcts-failure-guided-curriculum.md
  - ../entities/paper-hiking-in-the-wild.md
  - ../entities/paper-ssr-humanoid-open-world-traversal.md
  - ../entities/paper-passage.md
  - ../entities/paper-now-you-see-that-humanoid-vision-locomotion.md
  - ../entities/paper-pilot-perceptive-loco-manipulation.md
  - ../entities/paper-rpl-robust-humanoid-perceptive-locomotion.md
  - ../entities/paper-generate-track-improve.md
  - ../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md
  - ../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md
  - ../entities/paper-agile-perceptive-traversal-sparse-3d.md
  - ../entities/paper-perceptive-bfm.md
  - ../entities/paper-walk-these-ways-quadruped-mob.md
  - ../entities/paper-apt-rl-agile-perceptive-quadruped-locomotion.md
  - ../entities/ocs2-perceptive-mpc-go2.md
  - ../entities/paper-mgdp-generalized-depth-perception.md
  - ../entities/paper-p3.md
  - ../entities/paper-wm-loco.md
  - ../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md
  - ../entities/paper-cap-perception-blind-humanoid.md
  - ../entities/paper-watch-your-step.md
  - ../entities/paper-solo.md
  - ../entities/paper-cmoe.md
  - ../entities/smp-g1-mjlab.md
sources:
  - ../../sources/papers/dawn_arxiv_2609_29092.md
  - ../../sources/papers/cref_arxiv_2603_29452.md
  - ../../sources/papers/faststair_arxiv_2601_10365.md
  - ../../sources/papers/explicit_stair_geometry_arxiv_2605_09944.md
  - ../../sources/papers/ssr_arxiv_2605_30770.md
  - ../../sources/papers/now_you_see_that_arxiv_2602_06382.md
  - ../../sources/papers/pilot_arxiv_2601_17440.md
  - ../../sources/papers/rpl_arxiv_2602_03002.md
  - ../../sources/papers/generate_track_improve_arxiv_2609_31577.md
  - ../../sources/papers/dpl_arxiv_2510_07152.md
  - ../../sources/papers/ladderman_arxiv_2606_05873.md
  - ../../sources/papers/agile_perceptive_traversal_arxiv_2608_29769.md
  - ../../sources/papers/e_sds_arxiv_2512_16446.md
  - ../../sources/papers/dreamwaq_plus_arxiv_2409_19709.md
  - ../../sources/papers/extreme_parkour_arxiv_2309_14341.md
  - ../../sources/papers/discrete_terrain_minimal_proximity_sensing_arxiv_2606_31912.md
  - ../../sources/papers/ame_arxiv_2506_09588.md
  - ../../sources/papers/humanoid_pnb_ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ../../sources/papers/swap_parkour_arxiv_2606_19928.md
  - ../../sources/papers/light_loco_parkour_light_origins_2026.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/p3_arxiv_2607_25541.md
  - ../../sources/papers/vb_com_arxiv_2502_14814.md
  - ../../sources/papers/solo_arxiv_2608_26583.md
original:
  - ../../sources/papers/extreme_parkour_reading_arxiv_2309_14341_sp1.md
summary: "楼梯、台阶与离散障碍上的腿式/人形运动中心节点：按「是否显式地形感知」「上/下楼梯」「越障/跑酷」组织文献与概念，楼梯/越障方向的新工作也从这里找。"
---

# 楼梯与障碍 Locomotion（感知 / 盲走中心节点）

> **本页定位**：腿式与人形机器人在 **楼梯、台阶、沟壑、高台** 等 **离散接触地形** 上移动的 **策展索引**；按 **带感知 / 不带感知（盲走或隐式地形）**、**上楼 / 下楼**、**越障 / 跑酷** 三条轴组织站内已有页面；本主题的新工作会持续追加到本页「资料索引」。

## 一句话定义

**把「下一步踩哪里、身体多快过障」从平地 tracking 问题，升级为在离散可行接触集上的感知–规划–控制闭环（或盲走下的接触探测闭环）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Locomotion | Robot Locomotion | 楼梯/障碍场景下的足式移动任务 |
| DCM | Divergent Component of Motion | 落脚点规划与 capture 相关概念 |
| RL | Reinforcement Learning | PPO 等学感知行走策略 |
| PPO | Proximal Policy Optimization | 显式几何/感知条件化 loco 常用算法 |
| Sim2Real | Simulation to Real | 感知策略从仿真到户外真机 |

## 为什么重要

- **接触选择与动态平衡耦合：** 楼梯与垫脚石类地形上，错误落脚比平地更容易一次失稳；纯速度跟踪奖励常与隐式稳定项冲突（见 [FastStair](../entities/paper-faststair-humanoid-stair-ascent.md) 问题表述）。
- **感知与否决定能力上限：** 盲走可依赖本体历史、隐式地形想象或「碰后再改步态」，但 **前瞻台阶/缺口** 通常需要高程图、深度或点云（见 [Terrain Adaptation](../concepts/terrain-adaptation.md)）。
- **工程路线分叉：** 同一任务上并存 **model-based 落脚点 + RL**、**特权 teacher 蒸馏**、**端到端深度/点云策略**、**VLM 生成奖励** 等路线，本页用于横向对照。

## 分类坐标

| 轴 | 典型含义 | 站内代表工作 |
|----|----------|----------------|
| **感知** | 机载高程图 / 深度 / LiDAR / 点云进入策略或奖励 | FastStair、E-SDS、DreamWaQ++、PHP、Extreme Parkour |
| **盲走 / 弱感知** | 仅本体 + 隐式地形或接触后修正 | DreamWaQ 系盲走基线、部分「blind stair」RL、Walk These Ways 的 OOD 试参、[VB-Com](../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md) 的盲策略接管 |
| **楼梯** | 重复踢面/踏面、离散高度阶跃 | 上楼梯（FastStair）、下楼梯（E-SDS 分水岭）、四足楼梯竞速（DreamWaQ++） |
| **越障 / 跑酷** | 攀爬、翻越、沟壑、高台、技能链 | PHP、LightLP、ParkourFormer、Deep Whole-body Parkour、Hiking in the Wild、Extreme Parkour、SWAP |

```mermaid
flowchart TB
  H["楼梯与障碍 Locomotion 中心节点"]
  H --> P["带显式地形感知"]
  H --> B["盲走 / 隐式地形"]
  P --> SU["上楼梯 / 爬升"]
  P --> SD["下楼梯 / 下降"]
  P --> OB["越障 · 跑酷 · 野外"]
  B --> SU
  B --> SD
  B --> OB
  SU --> FS["FastStair · DCM+RL"]
  SU --> DW["DreamWaQ++ 楼梯"]
  SD --> ES["E-SDS 楼梯下降"]
  OB --> PHP["PHP 人形跑酷"]
  OB --> LLP["LightLP 无标签深度跑酷"]
  OB --> PF["ParkourFormer 未来监督"]
  OB --> EP["Extreme Parkour 四足"]
  OB --> SWAP["SWAP 四足 WM 跑酷"]
```

## 资料索引（站内）

### 人形 · 楼梯

| 感知 | 方向 / 场景 | 页面 | 要点 |
|------|-------------|------|------|
| **有**（机载高程图 + 深度重建） | **高速上楼** | [FastStair](../entities/paper-faststair-humanoid-stair-ascent.md) | GPU 并行 DCM 落脚点作训练监督；分速专家 + LoRA；LimX Oli ~1.65 m/s 上楼 |
| **有**（点云 BEV → 几何 token） | **上楼 · OOD 踢面** | [Explicit Stair Geometry](../entities/paper-explicit-stair-geometry-humanoid-locomotion.md) | 踢面/踏面/航向四维条件化 PPO；G1 户外 33 级；相对 MoRE 更高 OOD 成功率 |
| **有**（高度图 + LiDAR 奖励） | **多地形含下楼** | [E-SDS](../entities/paper-e-sds-environment-aware-humanoid-locomotion-rl.md) | VLM 生成环境感知奖励；论文称感知基线未能完成楼梯下降 |
| **策展** | 综述位 | [Hiking in the Wild](../entities/paper-hiking-in-the-wild.md) | 持续通过楼梯、沟壑、高台等复杂野外地形（感知徒步/跑酷簇） |
| **有**（64×48 前向深度，无高程中间层） | **上下楼梯 · 沟/台 · 室内 OOD** | [CReF](../entities/paper-cref.md) | 本体查询交叉注意 + GRU highway；足端点云可支撑落脚奖励；X2 Ultra 零样本 15/30 cm 楼梯 20/20、40 cm 台、80 cm 沟；训练代码未开源 |
| **有**（36×36 第一视角深度） | **上下楼梯 · 沟/台 · 户外长程** | [SSR](../entities/paper-ssr-humanoid-open-world-traversal.md) | 想象落脚点 + 潜空间对称 + 分地形 AMP；AgiBot X2 零样本 **1.3 km** 户外；90 cm 沟 / 45 cm 台 |
| **有**（3D LiDAR + elevation map） | **clutter 穿越（step/squeeze/duck）** | [PASSAGE](../entities/paper-passage.md) | Flow-matching planner **6.25 Hz** + WBC tracker **50 Hz**；100 h scene-aligned 数据；Jetson Orin 全 onboard **50** 布局 |
| **有**（24×32 立体深度 + 8 步增广） | **双向长楼梯 · 沟/台 · 跑酷** | [Now You See That](../entities/paper-now-you-see-that-humanoid-vision-locomotion.md) | 特权 height → 深度 DAgger；多 critic/discriminator；**30+ 级楼梯**、RDT-Bench **98.9%**；RSS 2026 |
| **有**（LiDAR 11×11 高程 + cross-attn） | **楼梯/高台 + 边走边操作** | [PILOT](../entities/paper-pilot-perceptive-loco-manipulation.md) | 单阶段 MoE 全身 LLC；G1 非结构化 loco-manipulation；相对 HOMIE/AMO 更低跟踪误差 |
| **有**（前+后深度，特权高程蒸馏） | **双向楼梯/坡/垫脚石 + 载荷** | [RPL](../entities/paper-rpl-robust-humanoid-perceptive-locomotion.md) | 分地形专家 + DAgger；DFSV/RSM 鲁棒多向；G1 真机 2 kg 载荷、22–30 cm 台阶与 60 cm 缝垫脚石 |
| **有**（双 raw depth，无 odom/高程图） | **户外楼梯 · 箱跳 · 走跑** | [GTI（Generate, Track, Improve）](../entities/paper-generate-track-improve.md) | Flow matching 生成 1.24 s 全身 plan + CLF-RL 50 Hz 跟踪；**AWR** 微调生成器 mode/地形一致；G1 **15 级楼梯**与跳箱；arXiv:2609.31577；代码待发布 |
| **有**（单深度 → 交叉注意力高程重建） | **上下楼梯 · 缝隙 · 可动平台** | [DPL](../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) | 现实深度合成进 RL 环 + 盲骨干多教师；无外定位；TienKung Ultra；重建 MAE 3.25 cm；IEEE RA-L |
| **有**（单胸深相机 → 逐格查询 16×32 高程） | **连续户外 1.5 km · 踏石 · 楼梯** | [SOLO](../entities/paper-solo.md) | QR 保边界 + TA-MSE 轨迹蒸馏；天工 Omni 零样本；应力 97.5% / 踏石 96%；截至入库日未开源 |
| **有**（深度历史 + per-foot 触地前瞻 query） | **户外/室内楼梯 · 平台 · 沟** | [FootQuery](../entities/paper-footquery-perceptive-humanoid-locomotion.md) | 预测下一触地点分布 → cross-attention 检索历史 depth；历史 ROI 监督；G1 单策略混合路线；arXiv:2609.21447；无官方代码 |
| **有**（机载深度 + VFM） | **梯子攀爬 · 梯上操作** | [LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) | 单参考 hybrid tracking 多几何专家 + DAgger+RL；RFM/VFM 零样本 sim-to-real；G1 双向 ~3.4 s/踏棍；梯顶 VR 双智能体操作 |
| **有**（双目深度 + 本体） | **梯子、栏、窗全身穿越** | [PACT](../entities/paper-pact-humanoid-traversal.md) | 少量示范接触策略组合、方向场、定时与 IK 生成训练参考，每类单独感知学生；G1 三类各 5/5，未开源算法 |
| **有**（机器人中心高程扫描 + identity-gated 残差） | **楼梯/块/坡/草地 · raw 参考 BFM** | [Perceptive BFM](../entities/paper-perceptive-bfm.md) | TCRS 离线监督 + PMT 四阶段；部署仍用 **原始人体参考**；G1 单策略覆盖 mocap 遥操作、舞蹈、杂技与户外 |
| **有**（本体历史 + 高程 CNN → VAE latent） | **踏石 / 楼梯 / 缺口 · VAE-PPO 优化** | [P³](../entities/paper-p3.md) | 不改感知架构，把 PPO clip 改成边缘策略似然；G1 真机 8/9/10（10 trial）；代码已开源 |
| **有**（单头戴深度 + RSSM 预测特征，无落脚标签） | **踏石 / 楼梯 / 沟 · 世界模型共训** | [WM-LOCO](../entities/paper-wm-loco.md) | 匹配 PPO 在沟/踏石 0%；G1 机载平均 93.3%；代码待发布 |
| **有**（低成本深度，无显式高程中间层） | **坡/楼梯/高台/宽沟 · 单阶段** | [TRAMP](../entities/paper-tramp-vision-assisted-bipedal-locomotion.md) | 层次特征 + MoE actor + 平地/楼梯地形相关 AMP；SJTU 人形真机户外杂乱场景；IEEE RA-L 2026；代码未开源 |
| **有**（雷达/仿真高程图 0.7×1.1 m） | **沟/台阶/栏/混合 · MoE 门控** | [CMoE](../entities/paper-cmoe.md) | SwAV 式对比学习防 Vanilla MoE 均匀激活；G1 真机 80 cm 沟、20 cm 连续台阶；ICRA 2026；官方 Isaac Gym [`Hoshi-No-Ai/CMoE`](https://github.com/Hoshi-No-Ai/CMoE)，mjlab 移植见 [senlanke/mimic `CMoE-G1`](../entities/smp-g1-mjlab.md) |
| **复合**（机载高程图 + 盲策略切换） | **沟/栏/动态障碍 · 感知失效恢复** | [VB-Com](../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md) | 视觉/盲双策略 + 仅本体回报估计器；G1/H1 真机；100% 高程噪声下完成率约 85%；ICRA 2026；代码 coming soon |
| **复合**（损坏深度 + WM 去噪 + 本体 VAE，**单策略**） | **楼梯/台/沟 · 感知质量连续退化** | [CAP](../entities/paper-cap-perception-blind-humanoid.md) | 深度噪声课程 + WM latent dropout；G1 清洁+部分遮挡 **39/40**；full cover 下 gap/platform 仍 0/5；CoRL 2026；代码待发布 |

### 四足 · 楼梯与崎岖

| 感知 | 场景 | 页面 | 要点 |
|------|------|------|------|
| **有**（点云 + 本体） | 楼梯 / 陡坡 / OOD | [DreamWaQ++](../entities/dreamwaq-plus.md) | 相对盲走 DreamWaQ 在困难楼梯显著领先 |
| **有**（机器人中心高程 + 注意力编码） | **稀疏垫脚石/梁/沟 · 四足+人形** | [AME](../entities/paper-ame-attention-based-map-encoding.md) | CNN+MHA 2.5D 地图；两阶段 PPO；ANYmal-D/GR-1 零样本泛化；可解释 foothold 注意力 |
| **有**（学习映射+不确定性 + AME-2） | **parkour + 稀疏/未见组合** | [AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) | Teacher–Student；ANYmal **~2 m/s** 跑酷；TRON1 0.48/0.88 m 攀台；Probabilistic WTA 融合 |
| **有**（足底 4×4 ToF，无相机/LiDAR） | 踏石 / 沟 / 平衡木 / 楼梯 | [离散地形最小感知](../entities/paper-discrete-terrain-minimal-proximity-sensing.md) | ETH RSL ANYmal-D；接触前局部几何 + LSTM-PPO；60 cm 沟、错落踏石 |
| **有**（单前向 D435，无高程图） | **楼梯/路缘/踏石/沟 · ego 记忆** | [Vision Locomotion（CoRL 2022）](../entities/paper-vision-locomotion-egocentric.md) | scandots PPO → 深度 DAgger；A1 **24 cm 楼梯 / 26 cm 路缘**；踏石 **94%**；Best Systems；**官方代码未发布** |
| **有**（MuJoCo 合成高程图→可落足凸区域） | **Go2 感知型模型控制 · 台阶** | [OCS2 Perceptive NMPC on Go2](../entities/ocs2-perceptive-mpc-go2.md) | OCS2 NMPC+WBC 控制适配与凸分解可视化；**落足区域约束默认关闭，尚不能完整爬楼**，与原论文 ANYmal 真机结果分开解读 |
| **有**（D435 深度 + 2D LiDAR） | **野外长程 · 楼梯/高台/垫脚石/沟** | [APT-RL（Science Robotics 2026）](../entities/paper-apt-rl-agile-perceptive-quadruped-locomotion.md) | TO+TVAE 力矩先验 + PPO；HOUND **1.1 km** 校园 / **0.34 km** 森林；**6 m/s** 峰值；trot↔bound 按地形与速度切换 |
| **弱 / 试参** | 楼梯等 OOD | [Walk These Ways](../entities/paper-walk-these-ways-quadruped-mob.md) | 人类调节行为参数 \(b\) 在楼梯、滑地等场景快速试错 |
| **仿真演示** | 楼梯模式 | [JackHan MuJoCo WalkE3](../entities/jackhan-mujoco-walke3-simulation.md) | 预训练策略含楼梯与扰动模式（仿真边界见页内说明） |

### 越障 · 跑酷（人形 / 四足）

| 平台 | 感知 | 页面 | 要点 |
|------|------|------|------|
| 人形 G1 | **深度** | [PHP（Perceptive Humanoid Parkour）](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) | motion matching 合成长程参考 + DAgger+PPO 单策略；官方代码、五组训练示例与 D435i 学生 ONNX 已公开，见该节点复现边界 |
| 人形 PM-01 | **头部固态 LiDAR（原始栅格）** | [Agile Perceptive Traversal](../entities/paper-agile-perceptive-traversal-sparse-3d.md) | AME-2+GRU 直接吃 E1R 稀疏回波；分阶段多教师蒸馏；猴架全序列真机 **14/15**、荡杆 0.5 m/s；截至 2026-09-04 未开源 |
| 人形 Lightbot 0 | **深度** | [Light-Loco-Parkour（LightLP）](../entities/paper-light-loco-parkour.md) | 稀疏种子 Real2Sim2Real + 多专家/转移组蒸馏；**无技能标签**；代码未开源 |
| 人形 G1 | **RGB-D** | [ParkourFormer](../entities/paper-parkourformer.md) | Transformer 查询历史 + 未来两步 AMP 监督；九类地形单策略 **93.96%**（arXiv v4；v3 为 93.85%）；代码 Coming Soon |
| 人形 G1 | **高程图局部 patch** | [Watch Your Step](../entities/paper-watch-your-step.md) | FPM 预测未来两步足点，只读取周围高程 patch；Isaac Lab 训练代码已公开 |
| 人形 G1 | **深度** | [Echo in the Steps](../entities/paper-echo-in-the-steps.md) | 显著性 prior + **门控记忆** + 交替对称损失；稀疏踏点/窄梁；CoRL 2026；Jetson Orin NX；代码 Coming Soon |
| 人形 | **深度**（策展） | [Deep Whole-body Parkour](../entities/paper-deep-whole-body-parkour.md) | 全身跑酷，与 PHP 同簇 |
| 四足 Go1 | **单目深度** | [Extreme Parkour](../entities/extreme-parkour.md) | 端到端跑酷；两阶段特权 scandots → 深度蒸馏 |
| 轮足 Go2-W | **深度块可信度 + 本体历史** | [TrustLoco](../entities/paper-trustloco.md) | 视觉退化时保持同一策略；爬台与跳沟分别评估 |
| 四足 Go1 | **原始深度 + 去噪 RSSM** | [DAWN](../entities/paper-dawn.md) | 带噪到干净重建 + 潜状态对齐；50 Hz 控制 / 10 Hz 深度；训练与仿真回放已开源，真机入口未见 |
| 四足 Apollo | **深度 + RSSM WM** | [SWAP](../entities/paper-swap-parkour.md) | 对称等变潜变量世界模型 + 等变 Actor-Critic；2.13 m 远跳 / 1.63 m 攀台 |
| 四足 | **扫描地形 + 深度 / 本体感知** | [FCTS](../entities/paper-fcts-failure-guided-curriculum.md) | 局部失败条件化生成训练地形，再以预算约束 MCTS 搜索课程；扫描施工场地路线测试，项目页未列代码 |

### 概念与方法（跨论文）

| 主题 | 页面 |
|------|------|
| 地形感知闭环 | [Terrain Adaptation](../concepts/terrain-adaptation.md) |
| 落脚点 / DCM | [Footstep Planning](../concepts/footstep-planning.md)、[Capture Point / DCM](../concepts/capture-point-dcm.md) |
| 特权地形 teacher | [Privileged Training](../concepts/privileged-training.md) |
| 运动任务总览 | [Locomotion](./locomotion.md)、[Humanoid Locomotion](./humanoid-locomotion.md) |
| 人形 RL 八层栈 | [Humanoid RL Motion Control Body System Stack](../overview/humanoid-rl-motion-control-body-system-stack.md) |

## 核心原理 / 方法栈

- **感知–控制路线（站内文献归纳）：** 显式地形/高程图 + RL、特权 teacher 蒸馏到深度学生、端到端深度/点云策略、model-based 落脚点 + RL、盲走本体历史，详见上方「分类坐标」与「选型速查」。
- **以 Extreme Parkour 为例（已通读原文，见 [通读归档](../../sources/papers/extreme_parkour_reading_arxiv_2309_14341_sp1.md)）：** 阶段 1 在仿真中以 scandots + 路点航向训练特权教师；阶段 2 用 DAgger 蒸馏为 conv-GRU 深度学生，并以「教师/学生混合（MTS）」航向缓解预测航向的分布漂移；奖励用世界系速度内积跟踪 + 脚部边缘惩罚统一多种行为。
- **可迁移结论（推断）：** 离散地形上「特权信息→可部署感知」的两阶段范式与足端边缘惩罚，是后续楼梯/跑酷工作的共同骨架。

## 工程实践

- **延迟与抖动处理：** Extreme Parkour 将深度延迟固定为 0.08 s、本体延迟固定为 0.016 s，深度 10 Hz、策略 50 Hz，运行于 Jetson NX（原文 §4.1）。
- **课程与奖励：** 自动地形课程（走过一半升级、不足期望距离一半降级），并在世界系计算速度跟踪以防策略绕障。
- **选型与误区：** 见下方「选型速查」「常见误区」。

## 局限

- 所引 Extreme Parkour 为 Unitree A1 四足，人形直接迁移需另行验证；其真机每地形仅 5 次试验，统计力度有限。
- 本页是策展索引，各论文的具体数值以对应实体页与原文为准；新工作的结论尚未经本页统一复现。

## 继续阅读

- 见下方「推荐继续阅读」与「资料索引（站内）」。

## 选型速查

| 你的目标 | 建议入口 |
|----------|----------|
| 人形 **高速上楼梯** + 规划引导 RL | [FastStair](../entities/paper-faststair-humanoid-stair-ascent.md) |
| **下楼** 或自动奖励设计 | [E-SDS](../entities/paper-e-sds-environment-aware-humanoid-locomotion-rl.md) |
| 四足 **单前向深度** + scandots 蒸馏 + 踏石/gap（A1，无高程图） | [Vision Locomotion](../entities/paper-vision-locomotion-egocentric.md) |
| 四足 **点云前瞻** 楼梯 | [DreamWaQ++](../entities/dreamwaq-plus.md) |
| 四足 **稀疏地形泛化** + 可解释地图注意力 | [AME](../entities/paper-ame-attention-based-map-encoding.md) |
| 四足/双足 **parkour 敏捷 + 未见稀疏组合** + 神经映射 | [AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) |
| 四足 **足底 ToF** 踏石/沟（无视觉栈） | [离散地形最小感知](../entities/paper-discrete-terrain-minimal-proximity-sensing.md) |
| 人形 **跑酷技能链** + 机载深度 | [PHP](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) |
| 人形 **无技能标签** 深度跑酷 + 稀疏种子扩张 | [LightLP](../entities/paper-light-loco-parkour.md) |
| 人形 **未来监督** Transformer 跑酷（单策略九类课） | [ParkourFormer](../entities/paper-parkourformer.md) |
| 人形 **稀疏踏点** + 深度 **门控记忆**（相对 Hiking +16.7 pt SR） | [Echo in the Steps](../entities/paper-echo-in-the-steps.md) |
| 人形 **单阶段 raw 深度**（无 2.5D 建图 / 无几何辅助目标）+ 落脚奖励 | [CReF](../entities/paper-cref.md) |
| 人形 **开放世界长程** + 想象落脚 | [SSR](../entities/paper-ssr-humanoid-open-world-traversal.md) |
| 人形 **立体深度 sim2real** + 特权蒸馏 + 跑酷/长楼梯 | [Now You See That](../entities/paper-now-you-see-that-humanoid-vision-locomotion.md) |
| 人形 **边走边操作** + LiDAR 高程 LLC | [PILOT](../entities/paper-pilot-perceptive-loco-manipulation.md) |
| 人形 **双向/多向** 深度感知 + **载荷** 爬楼梯/垫脚石 | [RPL](../entities/paper-rpl-robust-humanoid-perceptive-locomotion.md) |
| 人形 **生成–跟踪分层** + **双 raw depth**（无 odom）+ 走跑跳箱/户外楼梯 | [GTI](../entities/paper-generate-track-improve.md) |
| 人形 **单深度** + 学习高程重建（无外定位）+ 楼梯/缝隙 | [DPL](../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) |
| 人形 **连续公里级** + 单胸深相机 + 逐格高程 + 轨迹蒸馏 | [SOLO](../entities/paper-solo.md) |
| 人形 **深度历史** + **per-foot 触地前瞻 query**（无显式高程图） | [FootQuery](../entities/paper-footquery-perceptive-humanoid-locomotion.md) |
| 人形 **梯子攀爬** + **梯上遥操作**（稀疏踏棍） | [LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) |
| 人形 **稀疏悬空结构 / 猴架荡杆** + 原始固态 LiDAR（非高程图） | [Agile Perceptive Traversal](../entities/paper-agile-perceptive-traversal-sparse-3d.md) |
| 人形 **BFM 式开放 raw 参考** + **地形感知落脚/间隙**（楼梯/块/户外） | [Perceptive BFM](../entities/paper-perceptive-bfm.md) |
| 人形 **感知失效/动态障碍** 时在视觉策略与盲走间切换 | [VB-Com](../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md) |
| 人形 **单策略** 覆盖清洁深度→部分遮挡→间歇失效（WM 去噪 + proprio VAE） | [CAP](../entities/paper-cap-perception-blind-humanoid.md) |
| 已有 **VAE-PPO** 感知行走、课程上不去 / clip 异常 | [P³](../entities/paper-p3.md) |
| 四足 **极限跑酷** 端到端 | [Extreme Parkour](../entities/extreme-parkour.md) |
| 四足 **世界模型跑酷** + 对称等变 | [SWAP](../entities/paper-swap-parkour.md) |
| 理解 DCM / 落脚点如何进 RL | [Capture Point / DCM](../concepts/capture-point-dcm.md) |

## 常见误区

1. **「有相机 = 感知楼梯」** — 传感器数据必须进入 **可优化目标**（策略输入或奖励）；仅堆传感器而策略盲感知仍会高摔（E-SDS 的 Foundation-Only 对照）。
2. **「盲走永远不如感知」** — 盲走在平坦/轻度起伏可更省算力；楼梯/缺口往往要先 **接触探测** 再改步态，速度上限更低。[VB-Com](../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md) 在高程图失效时切回盲策略；[CAP](../entities/paper-cap-perception-blind-humanoid.md) 则赌 **单策略 + 去噪 WM + 噪声课程** 平滑吃掉中间退化态，但 full cover 下前向 gap/platform 仍会失败。
3. **「上楼梯文献可类推下楼」** — 下楼对前向质心、踏空与制动要求不同，仓库内 **下楼** 以 E-SDS 等为显式分水岭案例。
4. **把本页当论文深读** — 单篇机制细节见各 **entity** 页与 [Robot_Learning_Paper_Notebooks](https://github.com/ImChong/Robot_Learning_Paper_Notebooks)；本页只做 **挂接与对照**。

## 关联页面

- [G1-SSR](../entities/g1-ssr.md)：相同前视相机下用时序地形记忆支持往返台阶，统一地图与旧版结果分开。


- [AFP 对抗力先验](../entities/paper-afp-humanoid-parkour.md)：用训练期的全身接触力与刚体加速度先验学习手辅助翻箱；真机不要求测力。

- [ViSiR-Parkour](../entities/paper-visir-parkour.md)：单一教师、地形重分配课程和双目深度辅助零样本真机迁移。

- [SOLE Searching](../entities/paper-sole-searching.md)：用仿真落足结果监督机载感知，区分高度与实际脚部承载。

- [感知越障纵深路线](../../roadmap/depth-perceptive-locomotion.md) — Stage 3 楼梯/跑酷系统学习路径；本页为论文全景挂接枢纽
- [Locomotion](./locomotion.md) — 运动任务层总览
- [Humanoid Locomotion](./humanoid-locomotion.md) — 人形高程图与障碍反应
- [Terrain Adaptation](../concepts/terrain-adaptation.md) — 感知到动作的通用闭环
- [VB-Com](../entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md) — 视觉/盲策略复合：感知缺失时切盲走恢复（G1/H1，ICRA 2026）
- [CAP](../entities/paper-cap-perception-blind-humanoid.md) — 单策略 WM 去噪 + proprio VAE 连续适应感知质量谱（G1，CoRL 2026）
- [P³](../entities/paper-p3.md) — VAE 高程 latent + PPO 边缘似然；G1 踏石/楼梯/缺口
- [WM-LOCO](../entities/paper-wm-loco.md) — RSSM 预测特征；仿真沟/踏石上匹配 PPO 为 0%；G1 机载 93.3%
- [CReF](../entities/paper-cref.md) — 单阶段 raw 深度交叉注意 + 可支撑落脚奖励；X2 Ultra 零样本（arXiv:2603.29452）

## 推荐继续阅读

- [机器人论文阅读笔记：Collision-Free Humanoid Traversal in Cluttered Indoor Scenes](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Collision-Free_Humanoid_Traversal_in_Cluttered_Indoor_Scenes/Collision-Free_Humanoid_Traversal_in_Cluttered_Indoor_Scenes.html)
- FastStair 论文 HTML：<https://arxiv.org/html/2601.10365v1>
- FastStair 项目页：<https://npcliu.github.io/FastStair>

## 相关新研究

- [Terrain Traversal Without Motion Priors](../entities/paper-terrain-traversal-without-motion-priors.md) — 地形分类路由五专家并连续优化落足；部署保真仿真中验证混合地形穿越，真机结果待验证。

## 参考来源

- [PHP 官方实现与发布资产核查](../../sources/repos/php_parkour.md) — 2026-10-10 更新开源与示例复现边界
- [DAWN 论文摘录](../../sources/papers/dawn_arxiv_2609_29092.md)

- [FastStair 论文摘录（arXiv:2601.10365）](../../sources/papers/faststair_arxiv_2601_10365.md)
- [SSR 论文摘录（arXiv:2605.30770）](../../sources/papers/ssr_arxiv_2605_30770.md)
- [E-SDS 论文摘录（arXiv:2512.16446）](../../sources/papers/e_sds_arxiv_2512_16446.md)
- [DreamWaQ++ 论文摘录（arXiv:2409.19709）](../../sources/papers/dreamwaq_plus_arxiv_2409_19709.md)
- [Extreme Parkour 论文摘录（arXiv:2309.14341）](../../sources/papers/extreme_parkour_arxiv_2309_14341.md)
- [离散地形最小感知论文摘录（arXiv:2606.31912）](../../sources/papers/discrete_terrain_minimal_proximity_sensing_arxiv_2606_31912.md)
- [42 篇人形 RL 运动控制目录摘录](../../sources/papers/humanoid_rl_stack_42_catalog.md)
- [P³ 论文摘录（arXiv:2607.25541）](../../sources/papers/p3_arxiv_2607_25541.md)
- [Agile Perceptive Traversal 论文摘录（arXiv:2608.29769）](../../sources/papers/agile_perceptive_traversal_arxiv_2608_29769.md)
- [VB-Com 论文摘录（arXiv:2502.14814）](../../sources/papers/vb_com_arxiv_2502_14814.md)
- [ParkourFormer 论文摘录（arXiv:2605.25782）](../../sources/papers/parkourformer_arxiv_2605_25782.md)

- [DOTS：从单障碍动作学习连续穿越](../entities/paper-dots-humanoid-traversal.md)：五个孤立动作的成功示范回放与冻结风格奖励，十障碍仿真课程 91.57% 完成率；真机未验证。

- [Beyond Task Routing：条件可行运动族](../entities/paper-conditional-feasible-motion-families.md) — 区分候选覆盖与选择失败；固定交接下 G1 在线摆幅 6/6。
