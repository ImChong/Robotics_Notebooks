---
type: entity
tags: [paper, humanoid, amp, motion-prior, adversarial-imitation, hsi, sim2real, unitree-g1, shanghai-ai-lab, hkust]
status: complete
updated: 2027-01-02
arxiv: "2510.11072"
venue: arXiv
summary: "PhysHSI（arXiv:2510.11072）：AMP+混合 RSI 学搬箱/坐/躺/站起，判别器含物体位姿；真机 LiDAR+相机粗细分层定位，G1 室内外自然 HSI。"
related:
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../methods/amp-reward.md
  - ../tasks/loco-manipulation.md
  - ../concepts/sim2real.md
  - ./unitree-g1.md
  - ./paper-splitadapter-load-aware-loco-manipulation.md
  - ./paper-dimos-human-scene-motion-synthesis.md
  - ./paper-amp-survey-17-teamhoi.md
  - ./paper-amp-survey-14-husky.md
sources:
  - ../../sources/papers/physhsi_arxiv_2510_11072.md
  - ../../sources/papers/humanoid_amp_survey_15_physhsi_towards_a_real_world_generalizable_and_n.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
original: ../../sources/papers/physhsi_arxiv_2510_11072.md
authors:
  - "Huayi Wang"
  - "Wentao Zhang"
  - "Runyi Yu"
  - "Tao Huang"
  - "Junli Ren"
  - "Feiyu Jia"
  - "Zirui Wang"
  - "Xiaojie Niu"
  - "Xiao Chen"
  - "Jiahe Chen"
  - "Qifeng Chen"
  - "Jingbo Wang"
  - "Jiangmiao Pang"
---

# PhysHSI：可部署的真实世界人形–场景交互

**PhysHSI**（*Towards a Real-World Generalizable and Natural Humanoid-Scene Interaction System*，arXiv:2510.11072）收录于 [AMP 运动先验专题](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) **第 15/19** 篇。核心命题：把 AMP 从 **「走路更好看」** 推到 **「在真实场景里搬、坐、躺、起」**——仿真里用 **物体感知的对抗先验 + 混合 RSI** 学泛化，真机里用 **粗–细 onboard 定位** 闭环。

> 署名核对（2027-01-02）：[arXiv:2510.11072v1 作者元数据](https://arxiv.org/abs/2510.11072v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**在含物体轨迹的 retarget MoCap 上用 AMP 训练四类长时程 HSI 策略，判别器观测包含物体位姿以隐式阶段感知；部署时 LiDAR 里程计与 AprilTag 分层定位，使 G1 在室内外以自然动作完成搬箱与坐躺站起。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 风格奖励 $r^S$ 与任务/正则奖励联合优化 |
| HSI | Humanoid-Scene Interaction | 人形与椅子、床、箱子等场景物体交互 |
| RSI | Reference State Initialization | 从参考轨迹随机相位初始化以改善探索 |
| Sim2Real | Simulation to Real | 域随机化 + 观测 mask 对齐真机感知 |
| G1 | Unitree G1 Humanoid | 29 DoF；Mid-360 LiDAR + D455 相机 |
| PPO | Proximal Policy Optimization | 仿真策略优化算法 |

## 为什么重要

- **系统级而非单技能：** 同一管线覆盖 **Carry / Sit / Lie / Stand Up** 与 **风格化行走**（恐龙步、高抬腿）——AMP 作为 **跨任务自然性底座**。
- **物体进判别器：** $\mathbf{p}^{o_t}_{b_t}$ 写入 $\mathbf{o}^{\mathcal{D}}_t$，使判别器区分接近/抓取/搬运阶段——长时程 HSI 的关键设计，区别于平地 AMP。
- **真机感知工程：** FAST-LIO 粗定位 + AprilTag 细定位 + 抓取后 mask；全栈 **Jetson Orin NX onboard**，非实验室 MoCap 依赖。
- **下游锚点：** [SplitAdapter](./paper-splitadapter-load-aware-loco-manipulation.md) 以 PhysHSI 类 **冻结 AMP 搬箱策略** 为基线做负载感知适配。

## 流程总览

```mermaid
flowchart TB
  subgraph sim [仿真训练]
    data["AMASS/SAMP retarget<br/>+ 接触帧物体标注"]
    amp["AMP：$\mathbf{o}^{\mathcal{D}}$ 含物体位姿"]
    rsi["混合 RSI<br/>随机相位 + 随机场景"]
    ppo["PPO 非对称 AC"]
    data --> amp --> ppo
    rsi --> ppo
  end
  subgraph perc [真机感知]
    lidar["LiDAR 粗位姿 + FAST-LIO"]
    tag["AprilTag 细定位"]
    mask["抓取后 mask / FK"]
    lidar --> tag --> mask
  end
  subgraph robot [G1 部署]
    pol["29-D 策略"]
    perc --> pol
  end
  sim --> robot
```

## 核心机制（归纳）

### 1）数据与 AMP

- Post-annotation：先 retarget 得 $M_{\text{Robo}}$，再标接触关键帧 $\phi_1,\phi_2$ 规则生成物体轨迹。
- Actor 观测：5 步本体 + 任务观测（物体尺寸、位姿 6D、目标点）；动作 29-D 关节目标 + PD。
- 风格权重 $w^S$ **课程增大** + L2C2 平滑正则，抑制后期「刷分式」抽搐动作。

### 2）混合 RSI

- 从参考采样相位 $\phi$，随机化 $(\phi,1]$ 段场景（如搬箱目标点可与演示不同）。
- 部分 episode 从默认站姿 + 全随机场景启动，防止过拟合演示布局。

### 3）粗–细定位与 sim2real

| 阶段 | 方法 |
|------|------|
| 远距 | 手动 LiDAR 粗位姿 + 里程计传播（式 (6)） |
| 近距 | AprilTag → 自动切细定位 |
| 丢检 | 保留最近观测 + 里程计传播（式 (7)） |
| 动态箱 | 抓取后超阈值则 mask 物体位姿，靠本体完成 |
| 训练对齐 | 位姿噪声/延迟 + 与真机一致的 mask 规则 |

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. **≠ 纯 MoCap 跟踪：** AMP 学 **风格分布**，任务奖驱动物体交互；不是逐帧硬跟踪 AMASS。
2. **≠ DIMOS：** [DIMOS](./paper-dimos-human-scene-motion-synthesis.md) 为 **SMPL 运动学合成**；PhysHSI 是 **物理 G1 + RL + 真机**。
3. **判别器见物体 ≠ actor 作弊：** 非对称训练；部署 actor 仅见 onboard 可观测量（含可能 mask 的物体估计）。
4. **单机器人：** 多智能体协作见 [TeamHOI #17](./paper-amp-survey-17-teamhoi.md)。

## 实验与评测

- **仿真 Table I：** 相对无 AMP、无 RSI、无物体判别等基线，PhysHSI 在四类任务 **成功率 $R_{\text{succ}}$** 与 **自然度 $S_{\text{human}}$** 双高。
- **真机：** 室内外搬箱、坐椅、躺床、站起；多样物体尺寸与目标位置。
- **风格化行走：** 证明同一 AMP 管线可承载非任务必需的表现力动作。

## 与其他工作的对比

| 维度 | PhysHSI（本文，arXiv:2510.11072） | 无物体判别 / 无 AMP / 无 RSI 消融 | [TeamHOI #17](./paper-amp-survey-17-teamhoi.md) | [DIMOS](./paper-dimos-human-scene-motion-synthesis.md) |
|---|---|---|---|---|
| **交互载体** | **单台 Unitree G1 物理真机（29 DoF）** | 同平台仿真消融基线 | 双智能体协同搬运（2 个智能体） | SMPL 运动学人–场景动作合成 |
| **判别器观测** | 状态转移中显式加入物体相对位姿 $\mathbf{p}^{o_t}_{b_t}$，隐式区分接触阶段 | 缺物体位姿或风格项导致成功率 $R_{\text{succ}}$ 与自然度 $S_{\text{human}}$ 下降 | 面向双机协同约束 | 无物理真机闭环与实机感知栈 |
| **训练初始化** | **混合 RSI**（随机相位 + 默认站姿全随机场景防过拟合） | 无 RSI 难以泛化至新物体/目标布局 | 多智能体交互训练 | 运动学轨迹生成 |
| **实机定位栈** | LiDAR/FAST-LIO 粗定位 + AprilTag 精定位 + 遮挡后 mask 物体观测 | — | 偏仿真协同验证 | 不涉及机载传感器闭环 |

## 结论

**要把 AMP 从「走路更好看」推到真实 HSI，必须让判别器见物体位姿，并用粗–细 onboard 定位闭环。**

1. **任务覆盖** — 同一管线做 Carry / Sit / Lie / Stand Up 与风格化行走；AMP 是跨任务自然性底座，不是逐帧硬跟踪 MoCap。
2. **物体进判别器** — $\mathbf{o}^{\mathcal{D}}$ 含物体位姿，隐式区分接近/抓取/搬运阶段；非对称训练下部署 actor 仍只见 onboard 可观测量。
3. **混合 RSI** — 随机相位 + 随机场景，部分 episode 从默认站姿全随机启动，减轻对演示布局过拟合。
4. **训练细节** — 风格权重 $w^S$ 课程增大 + L2C2 平滑，抑制后期「刷分式」抽搐。
5. **真机感知** — LiDAR/FAST-LIO 粗定位 → AprilTag 细定位；丢检用里程计传播，抓取后可 mask 物体位姿；全栈 Jetson Orin NX。
6. **评测口径** — 仿真相对无 AMP/无 RSI/无物体判别等基线，$R_{\text{succ}}$ 与 $S_{\text{human}}$ 双高；真机验证室内外多样尺寸与目标。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant D as legged_gym/resources/dataset/
    participant G as legged_gym (Isaac Gym Preview 4)
    participant R as rsl_rl (PPO + HSI 模块)
    G->>D: 加载 Unitree G1 场景交互与人-物参考动作集
    G->>R: 在 Isaac Gym 6 类室内交互任务上并行步进环境观测
    R-->>G: 回传物理可行的全身交互动作策略并保存可渲染检查点
```
上述时序依据 `InternRobotics/PhysHSI` 官方仓库说明与 `legged_gym` + `rsl_rl` 训练栈组织结构。

## 关联页面

- [AMP & HumanX: 判别器驱动的风格学习](../methods/amp-reward.md) — 判别器加入物体位姿，并结合混合 RSI 与风格权重课程，需和场景定位误差分开检查。

- AMP 专题：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)（#15/19）
- 任务：[loco-manipulation.md](../tasks/loco-manipulation.md)、[sim2real.md](../concepts/sim2real.md)
- 协作对照：[TeamHOI #17](./paper-amp-survey-17-teamhoi.md)
- 动态平台对照：[HUSKY #14](./paper-amp-survey-14-husky.md)
- 下游：[paper-splitadapter-load-aware-loco-manipulation.md](./paper-splitadapter-load-aware-loco-manipulation.md)

## 参考来源

- [physhsi_arxiv_2510_11072.md](../../sources/papers/physhsi_arxiv_2510_11072.md)
- [humanoid_amp_survey_15_physhsi_towards_a_real_world_generalizable_and_n.md](../../sources/papers/humanoid_amp_survey_15_physhsi_towards_a_real_world_generalizable_and_n.md)
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md)
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)

## 推荐继续阅读

- [PhysHSI 项目页](https://why618188.github.io/physhsi)
- [arXiv:2510.11072](https://arxiv.org/abs/2510.11072)
- [SplitAdapter（负载感知适配）](./paper-splitadapter-load-aware-loco-manipulation.md)
