---
type: entity
project_id: tango-whole-body-vla-navigation
tags: [paper, humanoid, vla, vision-language-navigation, whole-body, unitree-g1, corl-2026]
status: complete
updated: 2026-12-03
arxiv: "2609.09158"
venue: "CoRL 2026 Spotlight"
project: https://tango-vla.github.io/
original:
  - ../../sources/papers/tango_arxiv_2609_09158.md
related:
  - ../methods/vla.md
  - ../tasks/vision-language-navigation.md
  - ../concepts/whole-body-control.md
  - ../concepts/whole-body-tracking-pipeline.md
  - ./unitree-g1.md
  - ./paper-humanoidvln.md
  - ./paper-fwbc-vla.md
  - ./paper-fsd-vln.md
  - ./nvidia-sonic.md
sources:
  - ../../sources/papers/tango_arxiv_2609_09158.md
  - ../../sources/sites/tango-vla.md
summary: "TANGO 在仿真合成通过障碍的全身参考动作，用视觉语言策略预测 G1 的 29 维关节目标与基座朝向，由 SONIC 执行；v2 报告仿真与真机对照。"
---

# TANGO：全身视觉–语言–动作模型驱动的杂乱环境人形导航 / Humanoid Navigation in Cluttered Environments with a Whole-Body Vision-Language-Action Model

## 一句话定义

TANGO 用语言、前视与下视 RGB 历史和本体感知预测全身动作片段，将侧身、下蹲和跨越纳入导航决策，再交给运动跟踪器执行。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
|---|---|---|
| VLA | Vision-Language-Action | 由视觉、语言等条件生成动作 |
| VLN | Vision-Language Navigation | 语言引导导航 |
| PET | Plan, Edit, Track | 离线规划、编辑、跟踪筛选流程 |
| RTC | Real-Time Chunking | 减少相邻动作块切换不连续 |
| WBC | Whole-Body Control | 执行全身参考的控制环节 |
| CR | Collision Rate | 仿真中至少发生一次碰撞的回合比例 |

## 为什么重要

一条平面路径可通行，并不意味着人形机器人的肩、手臂、躯干和摆动脚都能通过。TANGO 让上层策略预测全身参考而不是只输出平面速度或航点；这仍是高层策略加低层跟踪，并非由大模型直接闭环驱动关节电机。

## 核心原理

1. **合成监督。** 从 VLNVerse 和 SAGE-3D 筛出 578 个源场景，沿轨迹增加侧向、地面和头顶障碍。PET 先规划路线并生成全身步态，再结合障碍几何修改姿态、落脚点和抬脚间隙；SONIC 在物理仿真中筛除跟踪失败或碰撞的案例，通过后用于监督的是编辑后的**参考**动作，不是跟踪实际动作。共生成 64,633 条轨迹；表 6 的 211 RTX PRO 6000 GPU 小时是 PET 与渲染合计，不是模型训练成本。
2. **从观察预测块。** System 2 用 InternVLA-N1 权重初始化 Qwen2.5-VL-7B，按预算抽取前视、下视视频历史；System 1 的流匹配动作专家结合本体状态，滚动产生 29 维目标关节角与 6D 基座旋转表示。6D 表示是旋转编码，不是额外六个关节。
3. **云边分层。** 服务器跑 System 2/1；Jetson Orin NX 跑 System 0 的 [SONIC](./nvidia-sonic.md)。真机每 0.5 秒推理一次，每段 15 个 30 Hz 动作，重采样到 50 Hz 跟踪，底层约 200 Hz。论文约 20 ms 指观测传输，不是端到端控制延迟。

```mermaid
flowchart LR
  scenes["仿真场景与沿路线加障"] --> p["Plan：路径与全身参考步态"]
  p --> e["Edit：侧身、下蹲与跨越"]
  e --> t["Track：物理跟踪与碰撞筛选"]
  t --> data["通过筛选的参考动作与观察"]
  data -.-> expert
  obs["语言、双视角 RGB、本体状态"] --> vl["System 2：视觉语言上下文"]
  vl --> expert["System 1：流匹配与实时动作分块"]
  expert --> tracker["System 0：SONIC 跟踪"]
  tracker --> g1["Unitree G1"]
```

## 工程实践

- 复现实验应分开记录到达、碰撞、跟踪与重规划延迟；先在仿真核对动作顺序、基座旋转表示和 30→50 Hz 重采样，再对照 [全身动作跟踪管线](../concepts/whole-body-tracking-pipeline.md)。
- 现场验证时把指令是否明示通过方式作为独立实验变量；不要把明示「侧身／下蹲／跨越」的结果当作仅凭目标描述自主选动作的成功率。
- 尚未核实官方代码、权重或完整训练数据公开，图为论文系统流程，不是源码运行时序。

### 源码运行时序图

**不适用**：已核对 arXiv:2609.09158 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 实验与评测

- **常规仿真 VLNVerse（表 1）：** TANGO 只在本文比较中启用全身物理执行，其他方法按原协议瞬移；SR 与路径效率 SPL 必须分别阅读，不能当完全同条件排名。
- **杂乱仿真（表 2）：** 与微调 InternVLA-N1 + HumanoidPF 对照，SR 41.88%→43.75%，SPL 29.49→31.83，CR 15.81%→9.90%；该对照跟踪器另用 LiDAR。去掉 RTC 后 SR 降至 10.94%；去掉运动编辑后 CR 升至 20.60%（表 5）。
- **G1 真机（表 3）：** 短程约 10 米、长程约 30 米、单个难障碍三类，每种方法每类 3 个场景 × 5 次。TANGO 对微调 InternVLA-N1 + Unitree WBC 的成功次数分别为 12/15 对 11/15、8/15 对 6/15、10/15 对 6/15；平均碰撞分别 0.40 对 1.40、1.07 对 3.47、0.73 对 1.93 次/试验，不是仿真 CR。杂乱组指令明确告诉机器人应采取哪类穿越行为。

## 对比

[HumanoidVLN](./paper-humanoidvln.md) 可用于比较人形导航中的低层物理执行；[FSD-VLN](./paper-fsd-vln.md) 属视觉语言导航近邻；TANGO 的差异在于将上下肢协调写进全身参考输出，并通过仿真动作编辑补足挤窄通道、越障和避让头顶障碍的训练监督。

## 局限与风险

仿真训练的 TANGO 可零样本部署，但继承导航基座与通用跟踪器，不能理解为整个系统从零训练。真机比较仅覆盖少数场景；楼梯、低照度与视觉歧义仍是论文所列限制，不能把有限对照外推为环境无关的安全保证。

## 结论

论文支持语言导航通过关节级参考来协调全身；其中人体形态带来的通行约束必须在监督生成、动作块衔接与跟踪器能力三处同时处理。

## 关联页面

- [VLA](../methods/vla.md) · [视觉–语言导航](../tasks/vision-language-navigation.md)
- [Unitree G1](./unitree-g1.md) · [SONIC](./nvidia-sonic.md) · [FWBC-VLA](./paper-fwbc-vla.md)

## 参考来源

- [arXiv v2 原文归档](../../sources/papers/tango_arxiv_2609_09158.md)
- [官方项目页归档](../../sources/sites/tango-vla.md)

## 推荐继续阅读

- [TANGO v2 正文](https://arxiv.org/html/2609.09158v2) · [作者项目与演示](https://tango-vla.github.io/)
- [机器人论文阅读笔记：TANGO](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/TANGO__Whole-Body_Vision-Language_Navigation_in_Cluttered_Environments/TANGO__Whole-Body_Vision-Language_Navigation_in_Cluttered_Environments.html)
