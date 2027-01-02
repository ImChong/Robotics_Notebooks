---
type: entity
tags: [paper, humanoid, rl, motion-control, whole-body-tracking, perceptive-locomotion, parkour, sim2real, unitree-g1, tsinghua, shanghai-pil]
status: complete
updated: 2027-01-02
arxiv: "2601.07701"
venue: arXiv
summary: "Deep Whole-body Parkour（arXiv:2601.07701）：深度感知 + 全身运动跟踪统一框架，单策略在多障碍几何上完成 vault、dive-roll 等多接触跑酷；Isaac Lab + 自定义分组 Warp 射线投射。"
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-01-locomotion-base.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./project-instinct.md
  - ./paper-hiking-in-the-wild.md
  - ./paper-amp-survey-19-embrace-collisions.md
  - ./unitree-g1.md
sources:
  - ../../sources/papers/deep_whole_body_parkour_arxiv_2601_07701.md
  - ../../sources/papers/humanoid_rl_stack_23_deep_whole_body_parkour.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/humanoid_amp_survey_18_deep_whole_body_parkour.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
original: ../../sources/papers/deep_whole_body_parkour_arxiv_2601_07701.md
authors:
  - "Ziwen Zhuang"
  - "Shaoting Zhu"
  - "Mengjie Zhao"
  - "Hang Zhao"
---

# Deep Whole-body Parkour：感知式全身跑酷

**Deep Whole-body Parkour**（arXiv:2601.07701）隶属 [Project Instinct](./project-instinct.md)，在 [42 篇 RL 身体系统栈](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) 为 **#23/42**（03 感知式高动态运动），在 [AMP 专题](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) 为 **#18/19**（04 交互与长时程）。核心命题：**感知 locomotion** 只会用脚，**盲运动跟踪** 不会看障碍——本文把 **深度外感知** 接入 **全身参考跟踪**，让 vault、俯冲翻滚等 **多接触技能** 能按局部几何 **闭环改步态**。

> 署名核对（2027-01-02）：[arXiv:2601.07701v1 作者元数据](https://arxiv.org/abs/2601.07701v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**以动捕–LiDAR 配对的运动–地形数据集训练单策略 PPO：actor 读噪声深度与本体历史，跟踪相对参考系下的全身目标，在非结构化障碍上完成可容忍初始位姿偏差的感知式跑酷。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBT | Whole-Body Tracking | 全身参考运动跟踪控制接口 |
| RL | Reinforcement Learning | 大规模 Isaac Lab 并行训练 |
| PHP | Perceptive Humanoid Parkour | Instinct 跑酷簇姊妹方向 |
| GPU | Graphics Processing Unit | Warp 射线投射并行深度渲染 |
| G1 | Unitree G1 Humanoid | 动捕 retarget 与真机平台 |
| PPO | Proximal Policy Optimization | 非对称 actor-critic 训练算法 |

## 为什么重要

- **范式缝合：** 在 [运动小脑 64 篇地图](../overview/humanoid-motion-cerebellum-technology-map.md) 归类 **A 走路底座**（8/64）——手脚躯干 **一起** 参与跑酷，而非仅足式踏板。
- **闭环 vs 盲跟踪：** 盲 WBT 需精确摆放才能对齐预录轨迹；深度策略可 **缩步/伸步** 以对准撑手点——把脆弱 playback 变成可部署空间行为。
- **仿真工程贡献：** 分组 mesh 实例 + 预计算 group→mesh 表，万级并行深度 **~10×** 加速（Algorithm 1）——感知 WBT 训练吞吐的关键。
- **非 AMP 主线但专题收录：** 与 [Embrace Collisions #19](./paper-amp-survey-19-embrace-collisions.md) 共构 Instinct **全身极限运动** 版图；读 AMP 专题末段时应与 **Hiking #09**、[PhysHSI #15](./paper-amp-survey-15-physhsi.md) 对照。

## 流程总览

```mermaid
flowchart TB
  subgraph data [运动–地形对]
    cap["动捕专家跑酷"]
    scan["iPad LiDAR 场景网格"]
    gmr["GMR retarget → G1"]
    pair["剥离实验室上下文<br/>开放场随机实例化"]
    cap --> scan --> gmr --> pair
  end
  subgraph train [Isaac Lab · PPO]
    depth["1 帧噪声深度"]
    prop["8 帧本体历史"]
    ref["未来参考：关节/根位姿<br/>相对系 $T_{\text{rel}}$ 跟踪奖"]
    critic["特权：height-scan + 连杆真值"]
    depth --> pol["策略"]
    prop --> pol
    ref --> pol
    critic -.-> pol
  end
  subgraph skills [能力]
    vault["Vault 撑跳"]
    roll["Dive-roll"]
    climb["多接触穿越"]
  end
  data --> train --> skills
```

## 核心机制（归纳）

### 1）数据集与相对跟踪系

- 同步采集 **人体动力学 + 障碍网格**；GMR + 手工关键帧修正接触。
- **$T_{\text{rel}}$：** 机器人 xy/yaw + 参考 z/roll/pitch——解耦平面误差与垂直/俯仰模仿（Fig. 2）。
- 奖励：全局根位姿、相对系连杆位姿/速度、动作率与接触/力矩惩罚等（BeyondMimic 类简化跟踪）。

### 2）感知与非对称训练

- Actor：**深度图 + 本体**；Critic：**地形 height-scan**、连杆真值、完整参考。
- **自适应采样：** 按失败率过采样难「运动–地形对」（Algorithm 2）。

### 3）分组 Warp 射线投射

- 静态地形 group $=-1$（全员可见）；每机器人唯一 group（不见其他 env 的 ghost 机体）。
- 预计算 hash 表避免每射线遍历全局 mesh——大规模并行训练可行。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. **不是经典 AMP 论文：** 主奖励是 **参考跟踪** + 感知，非对抗运动先验；AMP 专题将其作为 **感知×全身** 收束参考。
2. **≠ 仅足式跑酷：** 强调 **手、躯干接触** 的 vault/翻滚；与 [Hiking in the Wild](./paper-hiking-in-the-wild.md) 踏板落脚跑酷互补。
3. **≠ PHP 重复：** 同属 Instinct 跑酷簇，本文侧重 **WBT+深度** 统一多技能；PHP 链式动态技能侧重点不同（策展导读原话）。
4. **数据非 AMASS 规模：** 定制 **接触丰富几何** 小集，质量重于数量。

## 实验与评测

- **仿真：** 多类跑酷动作 × 多样障碍几何；相对盲跟踪对 **初始距离/角度扰动** 更鲁棒。
- **真机：** Project Instinct 页展示深度 onboard、重复测试与下游蒸馏用例。
- **工程：** 射线投射加速与 Isaac Lab 大规模并行为可复现要素。

## 结论

**把深度外感知接入全身参考跟踪，单策略按局部几何闭环改步态，完成 vault、dive-roll 等多接触跑酷。**

1. **缝合感知 loco 与盲 WBT** — actor 读噪声深度与本体历史，跟踪相对参考系全身目标，可缩步 / 伸步对准撑手点。
2. **相对跟踪系 $T_{\text{rel}}$ 解耦误差** — 机器人 xy/yaw + 参考 z/roll/pitch，避免平面漂移破坏垂直 / 俯仰模仿。
3. **非对称 critic + 自适应采样** — critic 用 height-scan 与连杆真值；按失败率过采样难「运动–地形对」。
4. **分组 Warp 射线投射是吞吐关键** — 预计算 group→mesh 表，万级并行深度约 10× 加速。
5. **定位与数据边界要认清** — 主奖励是参考跟踪而非 AMP；强调手 / 躯干接触，与足式 Hiking 互补；数据为定制接触丰富小集，质量优先于规模。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant T as instinct_rl/train.py (InstinctLab)
    participant P as play.py --exportonnx
    participant C as g1_parkour.py (ParkourAgent + UnitreeNode)
    participant R as depth_latent_publisher.py (RealsenseMPCamera)
    T->>P: 训练感知全身跑酷策略并导出静态 ONNX 部署图
    R->>C: 从实机 Realsense 提取压缩深度特征隐向量
    C->>C: ParkourAgent 结合本体状态与深度特征推理全身关节目标通过 UnitreeNode 下发执行
```
上述时序依据 `project-instinct/InstinctLab`（`scripts/instinct_rl/train.py`、`play.py`）与 `project-instinct/instinct_onboard`（`scripts/g1_parkour.py`、`depth_latent_publisher.py`）。

## 与其他工作的对比

| 对比维度 | Deep Whole-Body Parkour（本文，arXiv:2601.07701） | [BeyondMimic](../methods/beyondmimic.md)（盲全身跟踪） | [Hiking in the Wild](./paper-hiking-in-the-wild.md) | [Light-Loco-Parkour](./paper-light-loco-parkour.md) |
|---|---|---|---|---|
| **感知与参考系** | **机载深度图 + 本体** + 相对跟踪系 $T_{\text{rel}}$（机器人 xy/yaw + 参考 z/roll/pitch） | 无外感知，纯盲跟踪参考运动 | 偏踏板落脚足式感知跑酷 | 无技能标签的 Lightbot 0 对照路线 |
| **接触范围** | 强调 **手、躯干与足部多接触**（vault 撑跳、dive-roll、攀爬） | 聚焦地面全身动作跟踪 | 聚焦足端离散落脚点 | 聚焦连续跑酷步态 |
| **工程加速** | 分组 Warp 射线投射（万级并行约 10× 加速）+ 失败率自适应采样 | 大规模 Isaac Lab 盲追踪 | 定制局部几何感知 | 轻量训练配置 |

## 关联页面

- 团队门户：[project-instinct.md](./project-instinct.md)
- RL 栈：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)（#23/42）
- AMP 专题：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)（#18/19）
- 姊妹：[paper-hiking-in-the-wild.md](./paper-hiking-in-the-wild.md)、[paper-amp-survey-19-embrace-collisions.md](./paper-amp-survey-19-embrace-collisions.md)
- 对照（无技能标签 / Lightbot 0）：[Light-Loco-Parkour（LightLP）](./paper-light-loco-parkour.md)
- 任务：[stair-obstacle-perceptive-locomotion.md](../tasks/stair-obstacle-perceptive-locomotion.md)
- [BeyondMimic](../methods/beyondmimic.md) — 对照全身参考跟踪与奖励设计，本文额外引入障碍几何和深度感知。

## 参考来源

- [deep_whole_body_parkour_arxiv_2601_07701.md](../../sources/papers/deep_whole_body_parkour_arxiv_2601_07701.md)
- [humanoid_rl_stack_23_deep_whole_body_parkour.md](../../sources/papers/humanoid_rl_stack_23_deep_whole_body_parkour.md)
- [humanoid_amp_survey_18_deep_whole_body_parkour.md](../../sources/papers/humanoid_amp_survey_18_deep_whole_body_parkour.md)
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md)
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md)
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)

## 推荐继续阅读

- [Deep Whole-body Parkour 项目页](https://project-instinct.github.io/deep-whole-body-parkour)
- [arXiv:2601.07701](https://arxiv.org/abs/2601.07701)
- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [AMP 专题长文](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)
