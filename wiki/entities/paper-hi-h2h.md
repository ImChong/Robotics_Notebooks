---
type: entity
tags: [paper, humanoid, pku, x-humanoid, baai, loco-manipulation, human-data, motion-retargeting, imitation-learning]
status: complete
updated: 2026-12-31
project_id: hi-h2h
arxiv: "2612.40758"
project: https://hi-h2h.github.io/
summary: "Hi-H2H 用任务同域可穿戴人类示范和头部锚定 Ego-IK，把中训练标签映射为 47 维真实机器人接口；以 2 h 真机示范取得 GR00T 84%、FasterWAM 76% 真机平均成功率，降低真机数据需求而非总训练预算。"
original: ../../sources/papers/hi_h2h_arxiv_2612_40758.md
sources:
  - ../../sources/papers/hi_h2h_arxiv_2612_40758.md
  - ../../sources/sites/hi-h2h.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/motion-retargeting-gmr.md
  - ../tasks/loco-manipulation.md
  - ./paper-gr00t-n1-7.md
---

# Hi-H2H：用真人全身运动做机器人策略中训练

## 一句话定义

**Human Motion Mid-Training for Data-Efficient Humanoid Learning**：先在目标任务现场采同步人类第一视角、全身和手指动作，用头部锚定 IK 得到与真机相同的动作接口，中训练通用策略，再用少量真实机器人数据后训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| Hi-H2H | Humanoid intelligence via Human-to-Humanoid transfer | 人类动作中训练到人形机器人迁移 |
| IK | Inverse Kinematics | 用末端几何目标反求机器人关节配置 |
| GMR | General Motion Retargeting | 运动学重定向对照方法 |
| WAM | World Action Model | 同时建模未来观测与动作的模型 |
| RTC | Real-Time Chunking | 使用固定动作前缀实现异步重规划 |
| KPE4 | Four-Keypoint Position Error | 腕踝四点位置误差 |

## 为什么重要

- 遥操作真人形机器人费人力、受机器数量和安全约束。论文对齐的是**任务视觉环境和动作结构**，而非任意互联网视频规模。
- 中训练和后训练共用机器人动作接口，减少跨本体状态/动作投影的重新初始化；但不是完全摆脱真机采集。
- 将动作频率、重规划频率、真实跟踪频率分离：上层输出参考轨迹、底层 WBC 保持平衡；不会让 WAM 每个 50 Hz 控制周期都做一次大模型推理。

## 核心原理

### 采集与五种监督接口

PICO 4 Ultra 左眼画面、Noitom 全身惯性捕捉与 MANUS 手套通过主机时间戳同步；以身体样本为基准最近邻匹配图像和手指，人工切段并标语言指令。保留 1–60 s 成功子任务，双腕/骨盆有效覆盖至少 70%、连续缺口不超过 2 s。过滤 19,578 子任务共 24.8 h（实际 24.37 h 训练，约 2% 记录用于验证），按完整 recording 划分，40 帧@30 Hz 窗口、stride 5。

| 监督路线 | 单帧 body 维度 | 总维度（+6 根姿态 +12 手） | 后训练 |
|---|---:|---:|---|
| Full（20 个骨盆相对人体位姿） | 180 | 198 | 重置 29 机器人关节相关投影 |
| Sparse（6 个人体位姿） | 54 | 72 | 同上 |
| GMR（运动学） | 29 | 47 | 复用完整权重 |
| Ego-IK（默认） | 29 | 47 | 复用完整权重 |
| Sim-Track（仿真实际执行关节角） | 29 | 47 | 复用完整权重 |

Ego-IK 在机器人浮动基座上约束头部原点及前向（允许视线轴滚转），把两腕、两踝目标转换到由 gaze 与重力定义的头坐标系；约束切空间内做阻尼最小二乘，姿态 prior 和时序残差作为软项，限位、地面及时序界约束进入可行集。每轮候选重新锚定头部并检查可行性。手指另行转换为每手 6 个 0–1000 执行器目标，不是 12 个独立关节角。

### 训练与部署流程

```mermaid
flowchart TB
  human["真实目标场景的人类示范\nPICO + Noitom + MANUS"]
  data["时间戳对齐与子任务语言标签"]
  body["头部锚定 Ego-IK\n腕踝目标与关节约束"]
  hand["手部映射 + 根姿态"]
  label["47 维机器人空间轨迹"]
  pre["预训练策略\nGR00T 或 FasterWAM"]
  mid["人类数据中训练\n分组 Flow Matching"]
  tele["少量天工真机遥操作"]
  post["真机后训练\n共享动作接口"]
  run["Jetson Thor TensorRT\n40 帧预测 30 Hz"]
  low["动作桥 50 Hz\nWBC + 手部执行器"]
  human --> data --> body --> label
  data --> hand --> label
  label --> mid
  pre --> mid --> post
  tele --> post --> run --> low
  low -->|"新状态/画面"| run
```

GR00T N1.7 保留 Cosmos-Reason2-2B 前 16 语言层，身体/根姿态与手动作分别用 32/16 层 Transformer；手分支读取身体 tokens，推理 4 次动作去噪。FasterWAM 用宽 1024 共享动作专家，读取 Wan2.2-TI2V-5B video transformer 的抽样块特征，训练另加视频 latent loss，推理 10 次动作去噪缓存视频特征。人体姿态、根姿态、手标签各组独立求有效元素 MSE 后等权平均，越过子任务的帧及干净 prefix 屏蔽。每阶段 30,000 AdamW updates，8 GPU，GR00T effective batch 512、FasterWAM 128；1,500 warmup→峰值 1e−4 再余弦衰减，BF16、seed 42。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 北京大学（Peking University）、北京人形机器人创新中心（Beijing Humanoid Robot Innovation Center）、北京智源人工智能研究院（BAAI） |
| 论文 | arXiv:2612.40758v2，2026-12-29 修订（v1 2026-12-24） |
| 真机 | 天工 3.0，Gemini 336 头部相机，BrainCo Revo 2 手（论文 §4.1 拼作 Reno2，Appendix E 与手册为 Revo 2），Jetson Thor |
| policy input/output | 最新 RGB + 当前子任务指令 + 47 维测得状态；输出 40×47 参考序列（29 关节 rad +6D root rotation +12 actuator） |
| 控制分层 | 动作序列 30 Hz，15 帧 / 0.5 s 重规划；5 帧 RTC prefix，约 0.167 s 重叠；过时帧跳过；桥接重采样 50 Hz，底层 WBC 用 IMU/关节状态执行 |
| 开放状态 | 论文与[官方展示](https://hi-h2h.github.io/)；截至 2026-12-31 未见项目专属训练/部署代码、权重、自采数据下载 |

## 实验与评测

### 数据效率（Table 1；每设置、每环境 5×10 回合）

五项办公任务：移动会议椅、拿瓶丢纸、走向垃圾桶、开门取遥控器归位、移动黑板。完全完成任务才算成功，人评；相同 checkpoint 评 Isaac Lab 与真机。

| 模型 | 人类数据 | 真机示范 | 真机 | 仿真 |
|---|---:|---:|---:|---:|
| GR00T robot-only | 0 | 120 min | 50% | 52% |
| GR00T + Hi-H2H | 25 h 名义 | 120 min | 84% (42/50) | 86% |
| GR00T robot-only | 0 | 360 min | 84% | 82% |
| FasterWAM robot-only | 0 | 120 min | 34% | 50% |
| FasterWAM + Hi-H2H | 25 h 名义 | 120 min | 76% (38/50) | 84% |
| FasterWAM robot-only | 0 | 240 min | 76% | 78% |

### 外部人类数据选样（Appendix F）

固定 80 min 真机/30k 中训练更新，GR00T。动作相关性用 11 维序列 DTW，画面用上方 60% 的 DINOv3 图像嵌入余弦距离；外部 EgoSuite / Xperience 条件匹配来源、动作、时长等混杂因素。

| 人数据 | 实机 | 仿真 |
|---|---:|---:|
| 无 | 8% | 18% |
| 同域办公示范 | 68% | 72% |
| 外部动作与图像均接近 | 60% | 66% |
| 仅动作接近 | 22% | 32% |
| 仅图像接近 | 28% | 36% |
| 均远 | 0% | 4% |
| 双近 + 100 h 随机数据 | 4% | 10% |

### 版本复核（2026-12-31）

v2 仍为21页，作者重写摘要，把人类数据25小时、真机数据2小时、GR00T 50→84%、FasterWAM 34→76%及与6/4小时 robot-only均值匹配明确列出。逐项比对 HTML 正文段落、标题、表行、图表标题和附录：提取364块→362块，唯一差分为删除 v1 的 LLM Usage Statement 标题和段落；PDF 首页同时删除 Ziluo Ding 的通讯作者标记（作者名单本身不变）、调整版式。v1全文已核读，本次核对v1/v2差分及官网公开正文；未新做机器人训练或试验。此前记录的 LLM 辅助仿真重建属于 v1 公开说明，v2 已删除该说明，不推断原因。

## 监督接口消融对比（Appendix H，开环误差）

6 h 真机后训练、1 h held-out 真机记录，开环评测。Ego-IK 将关节 MAE 从 1.536° 降到 1.259°（18.03%），四点 KPE4 从 24.90 降到 20.27 mm（18.59%，固定根位置/姿态）。Full/Sparse 仅降 KPE4 2.89%/4.58%，GMR 13.98%，Sim-Track 13.05%；GMR 手部 MAE 最低 12.16 actuator units。Sim-Track 参考 510 +反馈 960 维，十帧历史，50 Hz/200 Hz 物理步，采仿真执行角对齐 30 Hz；不同于高层策略接口。

## 结论

**任务同域、有机器人一致动作接口的人类运动中训练，能以额外人类数据减少昂贵的真实遥操作数据。**

1. 两小时真机示教下，GR00T 增益 34 个百分点、FasterWAM 42 个百分点；达到同等基线均值分别减少 66.7% / 50% 的真机示教时间。
2. 视觉和运动匹配两者都重要，固定训练预算时混入更多随机数据甚至负迁移。
3. Ego-IK 保持观察几何与机器人动作接口，比单纯保留人体坐标有更强开放环误差改善；不能据此断言所有场景下比 GMR/Sim-Track 闭环更优。
4. 高层动作帧频率 30 Hz、重规划 2 Hz、底层跟踪 50 Hz 是不同约束，RTC 维持交接不是消除时延。
5. 把数据采集节省与额外训练成本分别计量：论文报告同一设置每 8 h 班次机器人采集 1 h 可用数据，需要四人；单采集员约 6 h 人数据（6 倍吞吐、24 倍人效）。

## 工程实践

| 项 | 复现入口与边界 |
|---|---|
| 数据 | 同一地点和对象采真人/真机，保留 timing 差、录制级划分；先测 25 h 双近与随机混合的等更新预算 |
| 动作 | 对齐轴向、零位、头前向及手执行器通道，避免把 6D 根姿态当 6 自由度根位姿 |
| 部署 | 30 Hz 轨迹插值到 50 Hz，记录过期帧、RTC 切换、WBC 跟踪和完整任务成功 |
| 源码运行时序图 | **不适用**：官方主页未列可运行实现、策略权重或实际采集数据；上图是论文方法流程，不是实际源码调用图 |

## 局限与风险

- 两个策略骨干、固定办公室、单一真实人形平台、五任务；未证明跨场景、跨本体或任意新任务的零样本泛化。
- 额外中训练 30k 更新及人类数据采集不是免费；不能把真机示教节省等同训练算力或总数据节省。
- 人类数据近邻按机器人训练任务筛选，真实验收还应按场景/录制隔离。开放环 KPE4 使用固定根部，不等价于全身实时跟踪精度。
- 官网展示报告了实验，但目前不能从其入口下载训练源码/本项目权重/办公数据；没有实机独立复现。

## 关联页面

- [机器人数据管线](../methods/robot-learning-data-pipelines.md)
- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)
- [移动操作](../tasks/loco-manipulation.md)
- [GR00T N1.7](./paper-gr00t-n1-7.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 推荐继续阅读

- [Hi-H2H v2 原文](https://arxiv.org/html/2612.40758v2)（Appendix C–E：重定向与部署；F–I：筛选与评测）
- [官方项目页](https://hi-h2h.github.io/)

## 参考来源

- [论文原文归档](../../sources/papers/hi_h2h_arxiv_2612_40758.md)
- [官方项目页归档](../../sources/sites/hi-h2h.md)
