---
type: entity
tags:
  - paper
  - loco-manip-contact-survey
  - humanoid
  - loco-manipulation
  - teleoperation
  - robot-free
  - umi
  - data-pipeline
  - diffusion-policy
  - spatial-keypoint-retargeting
  - whole-body-control
  - baai
  - unitree-g1
status: complete
updated: 2027-01-02
arxiv: "2606.27239"
venue: "arXiv v1 (2026-06-25), withdrawn in v2 (2026-07-07)"
summary: "HumanoidUMI 已撤回。此页保留 v1 的五点 / 七点全身重定向、Unitree G1 真机消融与示范采集记录，作者指定后续更新见 BifrostUMI。"
original: ../../sources/papers/humanoidumi_arxiv_2606_27239.md
sources:
  - ../../sources/papers/humanoidumi_arxiv_2606_27239.md
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
related:
  - ../overview/loco-manip-contact-technology-map.md
  - ../overview/loco-manip-contact-category-01-contact-data.md
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../methods/diffusion-policy.md
  - ../concepts/motion-retargeting.md
  - ../concepts/whole-body-control.md
  - ./paper-loco-manip-07-wt-umi.md
  - ./paper-bifrost-umi.md
authors:
  - "Hongwu Wang"
  - "Chenhao Yu"
  - "Youhao Hu"
  - "Jiachen Zhang"
  - "Yuanyuan Li"
  - "Shaqi Luo"
---

# HumanoidUMI

> **版本提示**　作者在 [2026-07-07 的撤回说明](https://arxiv.org/abs/2606.27239v2)中指定后续更新归入 [BifrostUMI](./paper-bifrost-umi.md)。本页保留 [2026-06-25 的 v1](https://arxiv.org/pdf/2606.27239v1) 便于追溯，不将两条记录重复计入独立实验。

> 署名核对（2027-01-02）：[arXiv:2606.27239v2 作者元数据](https://arxiv.org/abs/2606.27239v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

HumanoidUMI 用双腕图像和人体关键点采集无机器人示范，再由扩散策略、空间关键点重定向和全身控制器将示范迁移到 Unitree G1。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| UMI | Universal Manipulation Interface | 无目标机器人、便携手持示教范式；本文扩展到人形全身 |
| SKR | Spatial Keypoint Retargeting | 保留任务相关度量几何的稀疏关键点重定向模块 |
| WBC | Whole-Body Control | 低层全身控制器跟踪 SKR 生成的 G1 参考 |
| TCP | Tool Center Point | 左右夹爪工具中心点，是五关键点动作的一部分 |
| VR | Virtual Reality | PICO 4 追踪腰、脚和手持控制器，用于 robot-free 采集 |
| GMR | General Motion Retargeting | 对照方法；全局/局部缩放会扭曲关键点度量结构 |

## 为什么重要

- **采集阶段不占用人形机器人**：相对 TWIST2/CLONE/Touch Dreaming 等 robot-in-the-loop 遥操作，HumanoidUMI 让人可以在没有 G1 的情况下采集训练示范。
- **保留全身任务语义**：只采手部轨迹无法表达弯腰、迈步、站稳、投掷蓄力；五关键点（骨盆、双 TCP、双脚）显式表达手、脚、腰协同。
- **关键点而非全关节动作**：高层策略不直接预测 G1 关节，降低跨人到机器人的形态耦合；SKR 和 WBC 负责落地到机器人本体。
- **数据效率有真机证据**：论文比较 10 分钟有效示范数量，HumanoidUMI 在 bimanual、throw trash、walk + coffee 上均快于 TWIST2；novice 在 walking coffee delivery 上为 **61 vs 1** 条。
- **与 WT-UMI 互补**：[WT-UMI](./paper-loco-manip-07-wt-umi.md) 更强调触觉/力监督与全身遥操作，HumanoidUMI 更强调 **robot-free** 数据入口。

## 流程总览

```mermaid
flowchart TB
  subgraph collect [Robot-free VR-UMI 采集]
    pico["PICO 4\n脚部 trackers + 腰部 tracker"]
    grippers["双 UMI 式夹爪\n鱼眼 RGB + 磁编码器开度"]
    keypoints["五关键点\npelvis / L-R TCP / L-R feet\n可选 L-R knees"]
    pico --> keypoints
    grippers --> keypoints
  end
  subgraph policy [高层 Diffusion Policy]
    obs["双腕 RGB(DINOv2)\n+ 15-D 下半身本体"]
    action["H=48 receding horizon\n47-D keypoint action chunk"]
    obs --> action
  end
  subgraph bridge [SKR 桥接]
    scale["只缩放腿部垂直距离\n保留其余度量关系"]
    ik["两阶段加权 IK\nroot pose + 29 joints"]
    scale --> ik
  end
  subgraph exec [低层执行]
    tracker["learned whole-body controller\n50 Hz reference tracking"]
    g1["Unitree G1\n真实五类任务"]
    tracker --> g1
  end
  keypoints -->|"采集时在线重定向"| scale
  grippers -->|"双腕图像"| obs
  ik -->|"采集时记录下肢关节"| obs
  g1 -->|"部署时编码器反馈"| obs
  action --> scale
  ik --> tracker
```

## 核心机制

### 1）Robot-free data collection hardware

采集系统由两部分组成：

| 模块 | 记录内容 | 作用 |
|------|----------|------|
| PICO 4 VR + 腰/脚 trackers | pelvis、left foot、right foot 等 6-DoF 姿态 | 捕获支持腿、迈步、弯腰等全身意图 |
| 双 instrumented grippers | 左右腕部 fisheye RGB、夹爪宽度、手持控制器 6-DoF | 复刻 UMI 的腕部视角与抓取动作 |
| 在线 SKR 可视化 | 采集时预览重定向后 humanoid motion | 及时发现不可达或不自然示范 |

系统通过 Pico SDK 与 XRoboToolkit 获得 SMPL 格式身体表示，再转换到机器人关键点坐标系。对于下肢参与更强的任务，可加入左右膝关键点形成七关键点版本。

### 2）High-level Diffusion Policy

高层策略是 Diffusion Policy 的全身扩展，动作空间不是关节，而是稀疏任务空间：

- **观测**：左右腕部 RGB 图像编码为 DINOv2 特征，融合三帧历史的 **15-D lower-body proprioception**（12 个腿关节 + 3 个腰关节）和 diffusion step。
- **动作**：默认 **47-D**，由五个关键点各自的 3D translation + 6D rotation 加两个夹爪宽度组成；七关键点版本为 **65-D**。
- **时序**：每次预测 **H=48** 的 receding-horizon chunk。
- **局部系监督**：未来关键点姿态相对 query-time pelvis / keypoint frame 编码，减少世界坐标差异带来的跨 episode 泛化问题。

### 3）Spatial Keypoint Retargeting（SKR）

SKR 的核心思想是“少缩放，保几何”：

1. 将人类关键点变换到机器人坐标系，以初始 pelvis 对齐。
2. 对足/膝等腿部相关关键点，只在 pelvis-local 的垂直方向乘以高度补偿系数（论文实验中 leg scale 为 **0.75**）。
3. 对 TCP、手部相对空间关系不做全局 rescale，保留抓取/放置任务中的度量距离。
4. 通过加权 IK 求解 robot-native reference：root position、root orientation、29 个 G1 关节。
5. 第一阶段优先足端支撑和朝向，第二阶段细化 pelvis 与 TCP；七关键点版本额外激活膝部约束。

图 6 比较的是整套重定向方案。SKR 保留手与目标的度量关系，但这组对照不能把效果单独归给垂直缩放系数。

### 4）Low-level whole-body controller

低层控制器在 MJLab 中训练，用本体反馈跟踪 SKR 输出的短时 reference motion chunk。输入包含当前 proprioceptive state 与重采样 reference window，输出 **29-D residual joint-position action**，再经裁剪/缩放和 PD 控制发送到 Unitree G1。这个分层让高层策略只关心任务几何，平衡与接触稳定由 WBC 负责。

### 5）采集与部署的接口

每次查询用左右腕各一张 224 × 224 图像和三帧下半身状态。采集时用在线重定向结果得到 12 个腿关节与 3 个腰关节的角度，部署时从机器人编码器读取。相对关键点位姿按当前骨盆坐标还原，两个夹爪宽度保持绝对量。

## 工程实践

| 维度 | 记录 |
|------|------|
| 机器人 | Unitree G1，29 actuated DoF |
| 采集设备 | PICO 4 VR、脚/腰 trackers、双手持 gripper、fisheye wrist cameras、磁编码器 |
| 控制频率 | 低层 whole-body controller 50 Hz；高层预测 H=48 chunk |
| 关键软件 | DINOv2 图像编码、Diffusion Policy、两阶段加权 IK、MJLab whole-body controller、Unitree SDK |
| 项目页核查 | [旧入口](https://baai-aether.github.io/HumanoidUMI/)已迁往 [BifrostUMI](https://baai-aether.github.io/BifrostUMI/) |

## 源码运行时序图

不适用。2026-12-22 复查，作者项目页仍标注 Code Soon，未提供该版本的采集、训练、部署实现或数据下载。上图按论文描述绘制。

## 实验与评测

以下是 v1 图 6–7 的 G1 真机结果，图注各标 20 次独立试验。不同任务移除的组件不同。

| 任务 | 完整方案 | 对照方案 | 改动 |
|---|---:|---:|---|
| 杂物桌面取放 | 95% | 25% | 用 GMR 替换 SKR |
| 双臂收集蔬菜 | 85% | 15% | 用 GMR 替换 SKR |
| 动态投球 | 90% | 0% | 去掉延迟匹配 |
| 桌下扔垃圾 | 90% | 65% | 七关键点减为五个 |
| 行走递咖啡 | 85% | 55% | 七关键点减为五个 |

表 I 单独统计十分钟内的有效示范数。递咖啡时，新手在 HumanoidUMI 与 TWIST2 下分别采到 61 条和 1 条，熟练者分别为 62 条和 5 条。样本只含两名操作者，不能将新手的倍数当作平均加速。

## 与相邻路线对比

| 路线 | 采集是否需要目标机器人 | 中间表示 | 适合任务 |
|------|------------------------|----------|----------|
| HumanoidUMI | 否 | 五/七关键点 + wrist RGB + gripper width | 腰腿参与的全身操作 |
| [Human-as-Humanoid](./paper-human-as-humanoid.md) | 否 | Ego-Exo 视频转 60-DoF action labels | PrimeU 高 DoF 上身操作 |
| [WT-UMI](./paper-loco-manip-07-wt-umi.md) | 更偏全身/触觉遥操作 | 触觉/力监督接触接口 | force-aware manipulation |
| TWIST2 类遥操作 | 是 | 机器人本体动作 | embodiment-consistent 数据 |

## 结论

**HumanoidUMI 的赌注是「采集端去掉机器人、表示端降到五个关键点」：用稀疏任务空间几何换来人到人形的数据入口，代价是把可行性全部押在 SKR 与低层 WBC 上。**

- 真正起作用的是 SKR 的「少缩放、保几何」——只在 pelvis-local 垂直方向对腿部关键点乘 **0.75** 高度补偿，TCP 之间的度量关系不做全局 rescale；换成 GMR 后桌面操作成功率下降，说明被扭曲的正是「手到物体」的真实空间关系。
- 高层 Diffusion Policy 预测的是 **47-D（七关键点 65-D）关键点动作块** 而非 29 个 G1 关节，形态耦合被推给 SKR + WBC；因此低层控制器不支持的姿态/接触就是硬边界。
- 消融给出三条依赖：latency matching 之于 动态投球、膝关键点之于 under-table / walking delivery、SKR 之于桌面操作，任一缺失对应任务即退化。
- 采集效率是它相对 robot-in-the-loop 遥操作的主要论据（10 分钟有效示范数高于 TWIST2，novice walking coffee delivery **61 vs 1**），但仍需 PICO trackers + 双 gripper 及时间同步、相机/夹爪延迟标定。
- 定位上与 [WT-UMI](./paper-loco-manip-07-wt-umi.md)（偏触觉/力监督的全身遥操作）互补。更名后的项目资料与评测见 [BifrostUMI](./paper-bifrost-umi.md)。

## 局限与风险

- **关键点表示有上限**：五关键点适合大幅全身几何，但对手指灵巧操作、接触力和物体微姿态表达不足。
- **低层控制器是强假设**：如果 WBC 不支持某种姿态/接触，高层再准确也无法部署。
- **硬件仍需定制**：采集不需要 G1，但需要 PICO trackers 与双 gripper，且要做时间同步、相机延迟和夹爪延迟校准。
- **跨平台复用需重新标定**：SKR 的 leg scale、IK frame offset、controller action scale 都与 G1 形态绑定。
- **未见公开实现**：外部目前无法完整验证采集、SKR、WBC 训练和部署栈。

## 关联页面

- [Loco-Manip 接触技术地图](../overview/loco-manip-contact-technology-map.md)
- [01 接触数据分类 hub](../overview/loco-manip-contact-category-01-contact-data.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Teleoperation](../tasks/teleoperation.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [Motion Retargeting](../concepts/motion-retargeting.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [WT-UMI](./paper-loco-manip-07-wt-umi.md)
- [BifrostUMI](./paper-bifrost-umi.md)

## 参考来源

- [HumanoidUMI 来源摘录](../../sources/papers/humanoidumi_arxiv_2606_27239.md)
- [具身智能研究室 Loco-Manip 接触专题](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md)
- [v1 全文](https://arxiv.org/pdf/2606.27239v1) · [v2 撤回记录](https://arxiv.org/abs/2606.27239v2)
- 项目页：<https://baai-aether.github.io/HumanoidUMI>

## 推荐继续阅读

- [UMI 项目页](https://umi-gripper.github.io/)
- [BifrostUMI canonical 页](./paper-bifrost-umi.md) — 项目页重命名/编号对照
- [Teleoperation 任务页](../tasks/teleoperation.md)
