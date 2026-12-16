---
type: entity
project_id: steer-s1
tags: [paper, world-action-models, manipulation, vla]
status: complete
updated: 2026-12-16
arxiv: "2612.15277"
project: https://hanyangyu1021.github.io/Steer-S1/
code: https://github.com/hanyangyu1021/Steer-S1
repository_owner: hanyangyu1021
original: ../../sources/papers/steer-s1_arxiv_2612_15277_v2.md
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../concepts/world-action-models.md
  - ../entities/robodojo.md
  - ../entities/robotwin.md
sources:
  - ../../sources/papers/steer-s1_arxiv_2612_15277_v2.md
  - ../../sources/sites/steer-s1.md
  - ../../sources/repos/steer-s1.md
summary: "Steer-S1 将 VLM 产生的子任务文字、目标框和图像空间末端轨迹转成连续机器人动作，并用带剩余路径的未来视频监督引导进度。RoboTwin 2.0 随机场景成功率由 55.6% 提至 69.4%。"
---

# Steer-S1：用可引导性预训练扩展世界动作模型 | Steer-S1: Scaling World-Action Models via Steerability Pretraining

## 一句话定义

Steer-S1 是一个既能只凭任务指令操作，又能把外部 VLM 给出的**做什么、碰哪个、往哪动**转化为连续动作的 WAM。论文作者来自香港科技大学、腾讯 Robotics X、福田实验室和吉林大学；以下以 2026-12-15 的 arXiv v2 为准。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World-Action Model | 联合学习未来视觉状态和动作 |
| VLM | Vision-Language Model | 此处负责解释场景并提出阶段性引导 |
| GPM | Guidance Progress Modeling | 在未来视频监督上显式画出目标框及剩余路径 |
| TCP | Tool Center Point | 统一到夹爪两指尖之间的工具参考点 |
| MoT | Mixture of Transformers | 独立的视觉、动作专家通过混合注意力交互 |

## 为什么重要

VLM 指出透明杯旁边哪只盒子该挪、从哪侧靠近，不必自己给每一步的精确夹爪姿态。连续策略利用当下画面和机器人状态解决深度、姿态、时序和接触。**二维引导像在相机图上划路线，不是机器人坐标系的三维末端目标，也不是关节命令。**

## 核心机制

- **统一示范。** SteerData 汇集六个来源、约 70 万段、6,500 小时。子任务、目标框和按相机/手臂分开的二维轨迹与示范对齐。各本体从法兰或腕部参考点变换到夹爪 TCP，坐标系约定为前、左、上。
- **联合去噪。** Wan2.2-TI2V-5B 视频专家和独立动作专家用混合注意力共享信息，以 flow matching 联合训练。GPM 未来帧画出随物体移动的目标框、只剩未走完的轨迹；静止不会因为时间流逝而消耗路径。没有单独的进度预测头。
- **学会接受不完美指令。** 预训练独立以 0.3 概率遮掉目标框和轨迹，保留文字；后训练只扰动条件帧上的引导，保留准确的未来视觉监督。
- **做一段再看一次。** S1 可以独立工作；S2+S1 在新观测下更新引导，先执行动作块前若干步再重规划。

```mermaid
flowchart LR
  D["异构示范 → 统一 TCP 与时序标注"] --> T["联合训练：视觉专家与动作专家"]
  P["GPM 监督：未来图像 + 跟踪框 + 剩余路径"] --> T
  O["RGB 与机器人状态"] --> W["Steer-S1"]
  O --> V["可选 S2：VLM"]
  L["任务指令"] --> V
  L --> W
  V -->|"子任务、目标框、二维路径"| W
  T --> W
  W --> A["连续动作块"]
  A --> E["执行前若干步"]
  E --> O
```

## 实验与评测

| 评测 | 作者报告 | 如何解读 |
| --- | --- | --- |
| RoboTwin 2.0 表 1，50 项 | S1→S2+S1：Clean 90.4→90.8%，随机 55.6→69.4%，总体 73.0→80.1% | 随机环境增益是 13.8 个百分点 |
| RoboDojo 表 2，五类等权 | 进度 41.67/100，成功率 34.24% | 进度不是成功率；Open 类的直接 Astra 成功率更高 |
| RoboDojo 表 6，10 项各 5 案例 | 同一 Terra：直接控制 0%→引导 34%，平均用时 118→5.3 min | 全回合含失败；约 22 倍是该配置的耗时比，不是动作推理频率 |
| XTrainer2 表 3，独立 S1 | 叠碗 Clean 20/20，干扰或光照变化 31/40；移液管 80→55% | 手机打包是分阶段进度，不能混成任务成功率 |
| XTrainer2 表 4，引导 | 井字棋 17/20、解题并操作 19/20、乱序摆放 20/20、类别匹配 18/20 | 两项上下文学习使用通用摆放训练示范，再由 VLM 从人类示范推断规则，不是零机器人训练 |
| RoboTwin 8 项随机场景消融 | 普通 RGB 未来监督 71%，GPM 80%；文字、框、轨迹、框+轨迹分别 35/54/72/80% | GPM 对照固定引导与动作监督，非完整 50 项平均 |

## 与其他工作对比

与直接让 VLM 逐步输出末端目标的做法不同，Steer-S1 让 VLM 提供低频粗引导、由预训练执行器生成连续动作。与普通 WAM 的数据规模对照来自相同八项随机任务、相同下游适配预算：750→6,500 小时分别提升 55 和 11 个百分点。两条曲线推理配置不同（引导对独立），不能把差额单独归因于数据量。

## 工程实践

源码基于 MIT，提供仿真推理与后训练。Hugging Face 可见预训练、RoboTwin 2.0、RoboDojo 三个检查点。复现可以先用匹配基准的权重做 S1，核对观测、归一化和动作后，再用同一布局加 S2。仿真端与策略端按 README 分环境，经 WebSocket 交互。论文真机双臂输入每臂为位置、四元数和夹爪开度，原始 16 维转换为 20 维双臂表示再映射进共享 80 维表示；示范 10 Hz，不等于硬件伺服频率。

### 源码运行时序（RoboDojo，单环境）

```mermaid
sequenceDiagram
  participant E as RoboDojo
  participant P as RoboDojoGPTVisualWAMPolicy
  participant V as VLM planner
  participant W as WebSocket WAM
  E->>P: update_obs_batch，编码图像和状态
  E->>P: get_action_batch
  P->>P: _finish_execution 汇总上一动作块观测
  P->>V: _plan_chunk / planner.predict，送观测和执行回执
  V-->>P: 子任务和粗引导
  P->>W: _wam_actions / predict_once，首请求附 visual_prompt
  W-->>P: EEF20 + actions_remaining
  loop 在同一动作块内读取剩余动作
    P->>W: predict_once
    W-->>P: EEF20 + actions_remaining
  end
  P-->>E: 转成 RoboDojo link6 原生动作
  E->>E: 执行动作，更新观测
```

时序对应固定源码中的 `benchmarks/robodojo/gpt/visual_wam/online.py`。这里只画正常执行分支；策略端会检查动作维数、数值与块边界，规划器报完成但仿真未确认时返回保持动作。未在本次入库运行模型或真机。

## 局限与风险

真机上作者报告外部 VLM 单次约 4 秒，S1 预测动作块约 150 ms，均不是传感器到电机端到端时延。有明确引导也不保证生疏动作能做出来。6,500 小时是论文预训练数据口径；已发布的引导数据是两套仿真后训练数据，不能据此推断完整 SteerData 或真机检查点已公开。

## 结论

Steer-S1 给出了 VLM 与 WAM 的可检查接口：用文字和二维几何传递意图，用本体状态与连续动作完成执行。看复现时应分别验收**引导是否正确**和**动作是否真正做成**。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md)
- [RoboDojo](../entities/robodojo.md)
- [RoboTwin](../entities/robotwin.md)
- [视觉语言动作模型](../methods/vla.md)
- [模仿学习](../methods/imitation-learning.md)

## 参考来源

- [论文 v2 与通读归档](../../sources/papers/steer-s1_arxiv_2612_15277_v2.md)
- [作者项目页归档](../../sources/sites/steer-s1.md)
- [官方代码、权重和数据归档](../../sources/repos/steer-s1.md)

## 推荐继续阅读

- 先对照论文 §3.1–3.5 的 TCP、GPM 和双系统边界，再看附录 A、C 对仿真与真机的观测、控制和验收定义。
