---
type: entity
tags: [paper, quadruped, humanoid, reinforcement-learning, perceptive-locomotion, attention, sim2real, eth, disney, anymal, fourier, science-robotics]
status: complete
summary: "AME（AME-1，Science Robotics 10(105) eadv3604）：CNN+本体条件 MHA 编码 2.5D 高程图，两阶段 PPO 在 ANYmal-D 与 GR-1 上实现稀疏地形泛化与可解释 foothold 注意力；官方无训练代码，Zenodo 数据 + SII-FUSC 社区 G1 复现。"
updated: 2026-11-21
arxiv: "2506.09588"
doi: "10.1126/scirobotics.adv3604"
venue: "Science Robotics 2025"
related:
  - ./paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ./smp-g1-mjlab.md
  - ./anymal.md
  - ./quadruped-robot.md
  - ./extreme-parkour.md
  - ./paper-discrete-terrain-minimal-proximity-sensing.md
  - ../concepts/terrain-adaptation.md
  - ../concepts/privileged-training.md
  - ../concepts/sim2real.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/pai_awesome_paper_176_attention-based-map-encoding-for-gen.md
  - ../../sources/papers/ame_arxiv_2506_09588.md
  - ../../sources/blogs/wechat_embodied_station_ame1_ame2_2026-09-10.md
  - ../../sources/repos/ame_locomotion_sii_fusc.md
  - ../../sources/repos/senlanke_mimic.md
original:
  - ../../sources/papers/ame_arxiv_2506_09588.md
---

# AME — Attention-Based Map Encoding

**AME**（*Attention-Based Map Encoding for Learning Generalized Legged Locomotion*，[Science Robotics 10(105), eadv3604](https://doi.org/10.1126/scirobotics.adv3604)，[arXiv:2506.09588](https://arxiv.org/abs/2506.09588)）由 **ETH RSL × Disney Research Zurich** 提出。

## 一句话定义

用 **CNN + 本体条件 MHA** 编码 2.5D 高程图，**两阶段 PPO** 在 **速度指令** 下于 **ANYmal-D** 与 **Fourier GR-1** 上实现稀疏垫脚石/梁/沟的 **零样本泛化** 与 **可解释落脚注意力**（后继见 [AME-2](./paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md)）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AME | Attention-based Map Encoding | 本文核心：高程图 + 注意力编码 |
| MHA | Multi-Head Attention | 以 proprio 为 query 对地图逐点加权 |
| CNN | Convolutional Neural Network | 保分辨率提取每格局部地形特征 |
| RL | Reinforcement Learning | PPO 训练端到端 loco 策略 |
| PPO | Proximal Policy Optimization | 并行仿真策略优化 |
| DRL | Deep Reinforcement Learning | 与 model-based / hybrid 对照的 learning 路线 |
| DTC | Deep Tracking Control | ETH 混合 MPC+RL 基线（本文 benchmark） |
| Sim2Real | Simulation to Real | 两阶段 DR + 感知噪声后零样本实机 |
| ANYmal | ANYbotics Quadruped | 12-DoF 四足实验平台 ANYmal-D |
| GR-1 | Fourier GR-1 | 23-DoF 人形实验平台 |

## 为什么重要

- **稀疏地形上的端到端 RL 泛化**：此前 **跑酷类** 端到端策略多 **过拟合训练分布**；**model-based / DTC** 可泛化但 **MPC 在退化高程图下给出不可行 foothold**、训练/部署 **算力重**（DTC 约 **14 天** 收敛）。AME 用 **注意力 map encoding** 在 **同一框架** 内兼顾 **精确落脚 + 不确定性鲁棒 + 跨地形泛化**。
- **可解释性**：MHA 权重 **可视化对齐未来 foothold**，无需 foothold 监督——对 **perceptive loco 调试与 sim2real** 有工程价值。
- **跨 embodiment**：**同一架构** 覆盖 **四足 + 人形**，实机 **零样本** 未见垫脚石布局；为 [AME-2](./paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) 的 **全局特征 + 神经映射 + teacher–student** 奠定编码器基础（论文中称 **AME-1**）。
- **相对 AME-2 的边界（文内对照）**：稀疏 Test1 成功率 **99.2%** 并不弱于 AME-2 teacher **96.8%**；差距主要在 **未见混合地形均值**（AME-1 **51.2%** vs AME-2 teacher **95.2%**）——缺 **全局语境 + 在线映射记忆**，而非「不会选 foothold」。详见 [AME-1→AME-2 技术地图](../overview/ame-1-to-ame-2-technology-map.md)。

## 核心信息

| 字段 | 内容 |
|------|------|
| **作者** | Junzhe He、Chong Zhang、Fabian Jenelten、Ruben Grandia、Moritz Bächer、Marco Hutter |
| **机构** | 苏黎世联邦理工（ETH Zürich）RSL；迪士尼研究院苏黎世（Disney Research Zurich） |
| **发表** | *Science Robotics* **10**(105)，**eadv3604**（2025-08-27） |
| **平台** | ANYmal-D（12-DoF 四足）；Fourier GR-1（23-DoF 人形） |
| **任务** | **速度指令** 跟踪；踏脚石、窄梁、缺口等 **稀疏地形** locomotion |
| **感知** | 机器人中心 **2.5D 高程扫描**（elevation mapping） |
| **训练** | 自定义 PPO；**4096** 并行 env；**两阶段**（理想感知基地形 → 难地形+噪声） |
| **开源** | **官方训练代码未发布**；[Zenodo 数据](https://doi.org/10.5281/zenodo.14499786)；社区 [SII-FUSC/AME_Locomotion](https://github.com/SII-FUSC/AME_Locomotion)（**非官方**，G1 + Isaac Lab） |
| **arXiv** | <https://arxiv.org/abs/2506.09588> |

## 流程总览

```mermaid
flowchart LR
  subgraph sense ["Exteroception"]
    hm["Robot-centric height map L×W×3"]
  end
  subgraph enc ["AME Encoder"]
    cnn["CNN local features per cell"]
    prop["Proprio MLP → query"]
    mha["MHA: attend steppable regions"]
  end
  subgraph pol ["Policy"]
    mlp["MLP → joint PD targets"]
    ppo["PPO two-stage curriculum"]
  end
  hm --> cnn
  cnn --> mha
  prop --> mha
  mha --> mlp
  mlp --> ppo
```

**与 model-based 的抽象对应（论文 Discussion）**：map encoding ≈ **隐式 contact planner**（注意力选 foothold）；后续 MLP ≈ **whole-body tracker**——但 **端到端联合训练** 缓解 **模型失配、滑移、可变形地面** 与 **分模块调参** 成本。

## 工程实践（训练与超参配方）

| 阶段 | 地形 | 感知 |
|------|------|------|
| **Stage 1** | Grid stones、pallets、beams、gaps/pits 等 **基地形** | **Privileged GT** 高程 |
| **Stage 2** | Pentagon stones、single-column stones、narrow pallets、consecutive gaps 等 | **噪声、漂移、推力**；载荷/摩擦 DR |

- **10 级地形课程**：走出边界升级，否则降级（Rudin et al. 式）。
- **网络与感知尺度**：点级 MHA（$d=64, h=16, n=1$）+ 2 层 kernel-5 零填充 CNN（保持空间网格分辨率，GR-1 扫描 `17×11`、ANYmal-D 扫描 `26×16`）。
- **PPO 与算力开销（原文 Materials & Methods）**：batch `24 × 4096 = 98304`、mini-batch `8 × 4096 = 32768`、5 epochs、clip 0.2、$\gamma=0.99$、GAE $\lambda=0.95$、desired KL `0.01`、entropy 系数 Stage 1 `0.005` → Stage 2 `0.002`；ANYmal-D 为 **18000 + 3600 epochs**（Tesla A100-40GB 约 6 天，24 s/epoch），GR-1 为 **15000 + 3200 epochs**（RTX 4090 约 3.5 天，14 s/epoch）。
- **Ablation**：无 Stage 1 初始化时，稀疏地形 **几乎不收敛**；全地形从头+理想感知（C2）或基地形+噪声从头（C3）均显著差于 **Ours**。

## 实验与评测

### ANYmal-D 仿真 benchmark

| 对照 | 相对本文 |
|------|----------|
| **DTC**（MPC+RL 跟踪） | 组合训练地形成功率 **低 26.5%**；12–20 cm grid stones、15 cm 窄梁 **<20%**（MPC 最小可踏面阈值） |
| **baseline-rl**（MLP 垫脚石 specialist） | 成功率 **低 77.3%**；过拟合 grid stones |
| **Velocity tracking** | 大速度指令下 DTC **常数步频** → 远 foothold 难跟踪；AME **自适应步频** |

- **Obstacle parkour**（Grandia et al.，训练未见）：GR-1 与 ANYmal-D **100%** 穿越。

### 实机亮点

- **零样本** 侧向/随机垫脚石、19 cm 梁、高度差踏石。
- **涌现行为**：ANYmal **膝撑攀爬/滑移恢复**；GR-1 **臂摆随地形变化**、**空中换脚** 达下一石、平衡木 **滑移快速跨步**。

### 网络 ablation

点级 **MHA + 保分辨率 CNN** 优于 **Transformer encoder**、**额外下采样 CNN**、**ViT**——尤其在 **未见地形** 成功率上。

## 源码运行时序图

**不适用（官方可运行训练代码尚未发布）。** 论文 Data availability 仅指向 [Zenodo 10.5281/zenodo.14499786](https://doi.org/10.5281/zenodo.14499786) 数据包。社区 [SII-FUSC/AME_Locomotion](https://github.com/SII-FUSC/AME_Locomotion) 为 **非官方 G1 + Isaac Lab** 复现（`run_train.sh` → 两阶段 `FINETUNE` → `run_play.sh`），与论文 ANYmal-D/GR-1 栈不同，见 [`ame_locomotion_sii_fusc.md`](../../sources/repos/ame_locomotion_sii_fusc.md)。

## 结论

**CNN + 本体条件 MHA 编码 2.5D 高程图，两阶段 PPO 在四足与人形上实现稀疏地形泛化与可解释落脚注意力。**

1. **注意力即隐式 foothold 规划** — MHA 权重可视化对齐未来落脚，无需 foothold 监督；map encoding ≈ 接触规划、后续 MLP ≈ 全身跟踪。
2. **两阶段课程不可省** — Stage 1 用理想感知基地形初始化，Stage 2 再上难地形与感知噪声；无 Stage 1 时稀疏地形几乎不收敛。
3. **相对 DTC / 专才基线更泛化** — 组合训练地形上 DTC 成功率低 26.5%，baseline-rl 低 77.3%；未见 obstacle parkour 上 GR-1 与 ANYmal-D 均 100%。
4. **点级 MHA + 保分辨率 CNN 更稳** — 优于 Transformer encoder、额外下采样 CNN、ViT，尤其在未见地形成功率上。
5. **依赖 elevation mapping，非无地图** — 2.5D 边界下 confined / 强 3D vault 不在 AME-1 主战场；敏捷与学习映射留给 AME-2。

## 与其他工作对比

| 路线 | 代表 | 稀疏地形泛化 | 可解释 | 本文 |
|------|------|--------------|--------|------|
| 端到端跑酷 | [Extreme Parkour](./extreme-parkour.md) | 弱 | 低 | **注意力 foothold** |
| 混合 MPC+RL | DTC | 中（MPC 敏感） | 中 | **纯 RL 更鲁棒** |
| 足底最小感知 | [离散地形 ToF](./paper-discrete-terrain-minimal-proximity-sensing.md) | 强（局部） | 中 | **机载高程 + 全身** |
| 后继 | [AME-2](./paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) | **+敏捷+在线映射** | 保留 | 编码器 v2 |

## 常见误区与局限

- **不是「无地图」**：依赖 **elevation mapping** 栈产 2.5D 扫描；与 **raw depth 端到端** 不同。
- **2.5D 边界**： confined / 强 3D 接触（vault 等）不在 AME-1 主战场；**AME-2** 补 **敏捷 parkour + 学习映射**。
- **训练成本**：数天 GPU；调参仍贵。
- **G1 mjlab 移植未验证：** [senlanke/mimic](./smp-g1-mjlab.md) 已注册 `AME-G1*`，但 README / `MIGRATION.md` 标明未跑训练与行为对齐；要可运行 G1 复现先看 [SII-FUSC/AME_Locomotion](https://github.com/SII-FUSC/AME_Locomotion)（Isaac Lab）。

## 参考来源

- [pai_awesome_paper_176_attention-based-map-encoding-for-gen](../../sources/repos/pai_awesome_paper_176_attention-based-map-encoding-for-gen.md)

- [ame_arxiv_2506_09588.md](../../sources/papers/ame_arxiv_2506_09588.md)
- [wechat_embodied_station_ame1_ame2_2026-09-10.md](../../sources/blogs/wechat_embodied_station_ame1_ame2_2026-09-10.md) — AME-1 vs AME-2 系统对照
- [ame_locomotion_sii_fusc.md](../../sources/repos/ame_locomotion_sii_fusc.md) — 社区 G1 复现（非官方）
- He et al., *Attention-Based Map Encoding for Learning Generalized Legged Locomotion*, [*Science Robotics* 10(105), eadv3604](https://doi.org/10.1126/scirobotics.adv3604) · [arXiv:2506.09588](https://arxiv.org/abs/2506.09588)

## 关联页面

- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 高程图与本体条件注意力为策略提供观测，PPO 训练阶段和感知编码器消融需分别检查。

- [AME-1→AME-2 技术地图](../overview/ame-1-to-ame-2-technology-map.md) — 两代系统对照阅读坐标
- [AME-2](./paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) — 全局特征、神经映射与 teacher–student
- [ANYmal](./anymal.md)
- [楼梯与障碍 Locomotion](../tasks/stair-obstacle-perceptive-locomotion.md)
- [Terrain Adaptation](../concepts/terrain-adaptation.md)
- [senlanke/mimic](./smp-g1-mjlab.md) — mjlab 上未验证的 G1 AME 迁移

## 推荐继续阅读

- [SII-FUSC/AME_Locomotion](https://github.com/SII-FUSC/AME_Locomotion) — Unitree G1 社区复现（Isaac Lab）
- [AME-2 项目页](https://sites.google.com/leggedrobotics.com/ame-2)
- [Learning Locomotion on Discrete Terrain via Minimal Proximity Sensing](./paper-discrete-terrain-minimal-proximity-sensing.md) — 同 ETH RSL 稀疏地形对照轴
