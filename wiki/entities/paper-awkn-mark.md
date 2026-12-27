---
type: entity
project_id: awkn-mark
title: AWKN-Mark
arxiv: "2612.41209"
project: https://engineai-robotics.github.io/Awaken/awkn-mark/
tags: [paper, humanoid, loco-manipulation, benchmark, real2sim, evaluation, engineai]
status: complete
updated: 2026-12-26
summary: "EngineAI T800 Pro 的全身移动操作基准，以18任务62阶段自动换指令并保持连续物理状态，发布清洗后1795条示范与Awaken-HI训练/接口；4320仿真试验、独立280次真仿测试表明阶段分数能区分整任务同分，正式模拟器仍待发布。"
original:
  - ../../sources/papers/awkn_mark_arxiv_2612_41209.md
sources:
  - ../../sources/papers/awkn_mark_arxiv_2612_41209.md
  - ../../sources/sites/awkn-mark.md
  - ../../sources/datasets/awaken-human-sim.md
  - ../../sources/repos/awaken-hi.md
related:
  - ./paper-awaken-hi.md
  - ./paper-humanoid-world.md
  - ./paper-humanoiddojo.md
  - ./paper-locoman-humanoid-benchmark.md
  - ../tasks/loco-manipulation.md
  - ../methods/vla.md
  - ../concepts/simulation-evaluation-infrastructure.md
---

# AWKN-Mark：全身移动操作阶段级基准与真机到仿真校准

## 一句话定义

在 43-DoF T800 Pro 上用物理阶段完成判据动态选择当前子任务语言指令，保留同一物理轨迹上累计的成功和失败，通过真实测量校准仿真，并比较相同部署权重的仿真与真机排名。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SR | Success Rate | 完整任务成功率 |
| SS | Stage Score | 终止时有效阶段积分占比 |
| ID / OOD | In / Out of Distribution | 训练分布内与扩展初始位置扰动 |
| WBT | Whole-Body Tracking | 全身参考跟踪 |
| GMR | General Motion Retargeting | 人体动作重定向 |
| 3DGS | 3D Gaussian Splatting | 实景外观重建 |
| MMRV | Mean Maximum Rank Violation | 真仿排序最大违反差的平均 |

## 为什么重要

整任务成功率为零的两种策略可能完全不同：一个从没抓起物体，另一个成功携带但放置失败。阶段积分让研究者定位仿真失败链并决定下一步训练哪类技能。评分规则提供当前阶段指令，故不评估自主长程任务分解能力。

## 核心原理

```mermaid
flowchart TD
    A["18任务与62物理阶段"] --> B["当前stage指令 + 左眼RGB + 本体"]
    B --> C["VLA/WAM或固定程序控制器"]
    C --> D["动作30Hz解码，重采样50Hz"]
    D --> E["WBT + 腕手，推进仿真"]
    E --> F["特权状态：空间/接触/稳定时长"]
    F -->|当前阶段达标| G["更新指令，丢弃未执行动作"]
    G --> B
    F -->|未完成或可恢复撤销| B
    F -->|终止| H["整任务 SR + 终止有效 SS"]
```

同一物理状态跨阶段连续；先前完成条件可能需要持续保持、撤销或使试验失败。SS 为终止时有效阶段比例对试验取均值（每任务等权），不是简单的到达最大阶段编号。例：双手搬篮需先抬高并双手保持接触，掉回原高度可撤销抬起积分；放置中的接触和稳定时长单列。

### 训练与公开数据不同层级

| 项目 | 数值/接口 |
|---|---|
| 示范采集 | 18任务 × 100（论文），其中12人工场景、6实景重建；PICO/GMR 全身与独立开闭手 |
| 实际公开数据 | [Awaken-Human-Sim](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim)，1,795条/968,852帧，3.80 GB 压缩包；5条异常被去除 |
| 训练 / holdout | 1,615 / 180 episode，868,902 / 99,950帧；同采集 session 可能跨 split |
| 原始状态及动作 | 各57D：0:29体关节，29:34移动命令，34:48双手角，48:50开闭，50:53根位置，53:57 wxyz根姿态 |
| 当前模型接口 | 37D内部状态、40D行为；外部38D绝对根和关节姿态＋两手，50步30Hz；默认忽略原57D的29:48 |
| 频率区别 | native50Hz / 双目捕获60Hz / 数据30Hz；部署再解码到50Hz身体跟踪；物理步长2ms在论文标定实验中确定 |
| 数据许可 | 自定义 research non-commercial；禁止转发、商用及发布训练权重需授权，论文数据画面亦需书面授权；官方HI预训练/仿真权重另为Apache-2.0 |

## 工程实践：实际源码运行时序（训练/接口已公开，正式仿真器未开放）

```mermaid
sequenceDiagram
    participant T as examples.awaken_mark.train
    participant D as Dataset and stats
    participant P as Awaken-HI policy
    participant S as WebSocket server
    participant E as Evaluator or synthetic client
    T->>D: validate split and training statistics
    T->>P: shared trainer, 40000 updates
    E->>S: connect and verify v2 handshake
    E->>S: reset seed or infer, image/state/lang
    S->>P: predict_action with one left RGB and state38
    P-->>S: 50 by 38 absolute poses
    S->>S: finite, unit quaternion, binary hand checks
    S-->>E: JSON result and request id, optional seeded hash
    Note over E,S: Full evaluator simulator is not in public repository
```

官方 [example](https://github.com/engineai-robotics/Awaken-HI/tree/8829bff040f42eac303a5f887e7af1262abcc95f/examples/awaken_mark) 的 trainer 默认8设备×4样本、40000步、50帧 chunk、无 RTC 和周期评估；`serve.py` 监听本地19300，单左眼224×224 RGB、绝对38D、文本，返50×38；二进制 MsgPack request、JSON response；锁串行化共享模型/RNG，拒绝 rtc 字段、非30Hz dt、错误 shape/四元数；支持 reset seed 和动作 SHA256。正式部署真机有不同 RTC 设置，不能混用。CPU 对原始 action_chunk 函数做6个合成验证（正确、手阈值、非二进制、错误长度、非单位四元数、NaN），全部通过；未加载模型、训练或启动真实/远程评测。

## 评测与结果

6方法×18任务×2分布×20匹配初始状态=4320次仿真闭环试验；五学习方法采用相同训练集与40k updates、global batch32、seed42。Awaken-RUA 则每任务128次探索编写固定 Python 控制器，无示范，评测不再调用LLM，训练预算不同。

| 方法 | ID SR / SS | OOD SR / SS |
|---|---:|---:|
| Awaken-RUA | 85.00% / 92.56 | 59.17% / 71.70 |
| Awaken-HI | 60.56% / 71.99 | 42.78% / 56.74 |
| WB-WAM | 52.78% / 64.77 | 35.83% / 48.09 |
| π0.5 | 45.56% / 62.35 | 33.61% / 48.04 |
| Ψ0 | 28.61% / 45.80 | 22.22% / 37.06 |
| GR00T N1.7 | 24.72% / 45.32 | 17.78% / 36.31 |

61 对相同 SR 中48 对 SS不同，其中7对相差≥10分；零SR 40对中33对SS不同。按前序阶段仍保有积分的 eligible 阶段计算，place/release OOD下降23.4pp，grasp/setup下降22.0pp，approach/align下降1.3pp（条件概率非无条件整任务成功率）。长任务 OOD：学习方法均≤15%。

### Real-to-Sim：不要将成功率相近当成校准正确

采用 LiDAR floor、相机内外参与时间、质量/碰撞、控制器和关节延迟校准。真实500Hz日志拟合25身体关节延迟8ms（4物理步），腕延迟10ms+7.3–10.6ms lag。命令用录制反馈 replay 重建 WBT 输出 0.001° RMS，而仿真反馈下无接触段30→50Hz重采样关节6.76→1.73°、腕59.2→12.9mm。44 held-out手事件闭合阈值时差187.9→6.7ms。相机旧参数甚至让 sorting 仿真70/78更接近真69/78，但杯子投影误差1.2→17.4像素；正确标定62/78。取消共享五动作前缀降至4/78。38比较未调整 McNemar p，跨任务11个Bonferroni区间均包含零。

独立验证固定标定后两真实部署权重零样本转仿，3完整任务＋货架4阶段范围，各组每策略每环境10次＝280试验：

| 任务 | Awaken-HI 真/仿 | GR00T N1.7 真/仿 |
|---|---:|---:|
| 放药 | 90/90 | 70/60 |
| 货架上架（四段均值，非完整任务 SR） | 97.5/90 | 57.5/30 |
| 物体分类 | 90/80 | 60/10 |
| 取篮 | 90/80 | 20/10 |

等权4任务8配对 Pearson 0.902、MMRV .0625，7/8仿真低估。每任务排名均一致；不能推断仿真真机成功率高度一致，初始状态跨域也可能不同。7组等权 Pearson .893、MMRV .079。

## 对比与选型

| 基准 | 任务与平台 | 阶段/真仿边界 |
|---|---|---|
| AWKN-Mark | T800 Pro，18、62 stage | 物理判据驱动子指令；选定阶段独立起点；真仿固定权重排名 |
| HumanoidDojo-Main | G1，40 | 整任务指令并阶段评分，非本文的连续子指令切换 |
| Humanoid World | G1 主任务集22（论文表1口径） | 阶段评分与真仿校准/排名；无本文列出的中间起点释放 |
| LocoMan-Base | G1，36 | 阶段评分，无本文校准与排名协议 |

数量使用 AWKN-Mark 表1的相应子集口径，不表示其他论文全部任务规模。不同平台、任务和指令粒度下，不能直接按整体 SR 比较。

## 结论

阶段评分有诊断价值，标定真仿排名有筛选价值，但不等于真实自主执行或跨机器人通用。优先使用已开放数据和合成协议测试验证自己的输入输出，再通过完整仿真与真实硬件评价任务成功和安全。

## 局限与风险

正式 AWKN 模拟器、场景资产、自动评分代码尚未公开，外部评测需官方团队申请执行；[Awaken-HI](paper-awaken-hi.md) 后训练与独立接口公开，不是全平台开源。OOD仅起点变化为主，不是跨本体/物体/空间全泛化；真仿仅两策略四任务，同一策略始终领先，不能验证接近分数及交叉排名。模型权重、独立数据与模拟器许可分离，禁止将上述作者报告当独立复现。

## 关联页面

- [Awaken-HI](paper-awaken-hi.md) — 同一 T800 VLA 与训练/接口仓。
- [Humanoid World](paper-humanoid-world.md) — 真仿基准与校准、评测排名。
- [HumanoidDojo](paper-humanoiddojo.md) — 长程操作及阶段积分。
- [LocoMan](paper-locoman-humanoid-benchmark.md) — 全身移动操作数据与基准。
- [VLA](../methods/vla.md) — 分阶段语言条件模型输入、动作块与下层控制器接口。
- [移动操作](../tasks/loco-manipulation.md) — 全身和手操作。
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md) — 对照评测条件与经校准的排名。
- 结合分阶段过程分数与整任务成功率，定位失败出现在任务的哪一阶段。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [论文全文精读](../../sources/papers/awkn_mark_arxiv_2612_41209.md)
- [官方网站与评测申请](../../sources/sites/awkn-mark.md)
- [数据发布与57D语义](../../sources/datasets/awaken-human-sim.md)
- [Awaken-HI 仓库与专用接口](../../sources/repos/awaken-hi.md)

## 推荐继续阅读

- [AWKN-Mark arXiv](https://arxiv.org/abs/2612.41209)
- [AWKN-Mark 项目页](https://engineai-robotics.github.io/Awaken/awkn-mark/)
- [训练文档与专用源码](https://github.com/engineai-robotics/Awaken-HI/tree/8829bff040f42eac303a5f887e7af1262abcc95f/examples/awaken_mark)
- [AWKN 数据](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim)
