---
type: entity
project_id: injepa
arxiv: "2610.23896"
code: https://github.com/zhuxun132/InJepa
tags: [paper, uestc, visual-navigation, world-model, jepa]
status: complete
updated: 2026-12-07
summary: "InJePA 将图像目标导航候选拆成局部潜在意图、动作和预测结果，让结果回流到下一步意图和动作。论文 v2 对照 Habitat 仿真和 Lite3 四足零样本迁移，公开 V-JEPA 版评测代码与 E12 检查点。"
sources:
  - ../../sources/papers/injepa-arxiv-2610-23896.md
  - ../../sources/repos/zhuxun132-injepa.md
original:
  - ../../sources/papers/injepa-arxiv-2610-23896.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/generative-world-models.md
---

# InJePA：耦合 JEPA 世界模型的意图优先视觉导航规划 / InJePA: Intention-First Latent Planning with Coupled JEPA World Models for Visual Navigation

## 一句话定义

给定当前图像和目标图像，InJePA 在每一步先预测希望到达的**局部视觉状态**，再选择动作并预测它实际会带来什么；预测结果用来构造同一候选的下一步，不只是事后给整串动作打分。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 预测目标的潜在表示，而不是生成像素 |
| SR | Success Rate | 在该评测预算和到达半径下抵达目标的比例 |
| SPL | Success weighted by Path Length | 对成功结果再按路径效率加权 |
| MP3D | Matterport3D | 本文 Habitat 训练、评测所用室内场景数据 |

## 核心信息

- Siming Zhou 等，电子科技大学与西安建筑科技大学；以 2026-11-27 的 arXiv v2 为准。
- 输入是相机观测、目标图像和近期观测动作历史，不是文本指令；输出是前进、左转、右转、停止等离散动作。
- 论文对照 V-JEPA 2.1、DINOv3、CroCo；作者公开版评测入口以 V-JEPA E12 为主。

## 为什么重要

把“希望动作后看到什么”与“这个动作实际会导致什么”分开，能在同一候选里修正下一步目标，尤其适合目标暂时不可见、需要转向找路的场景。但它并不替代地图、避碰系统或真机安全措施。

## 方法与核心原理

1. 冻结编码器把当前图像与目标图像映射到空间特征网格。
2. 提议 JEPA **Q** 按目标、历史、当前候选预测状态生成局部意图；动作模型 **G** 把意图与当前状态的差转成动作。
3. 前向 JEPA **F** 以该动作预测后继潜态。Full 机制把后继状态回流给下一次 Q 与 G，而不是把意图当成自然发生的结果。
4. 对每个候选比较预测终点与目标的距离，并惩罚全程偏离意图最严重的一步。默认 8 条候选、4 步预测，只执行胜出候选的首动作，获取实际观测后重新规划。执行时不更新网络参数。

```mermaid
flowchart LR
    A["当前图像、目标与历史"] --> B["冻结视觉编码"]
    B --> Q["Q：提议局部意图"]
    Q --> G["G：由状态差选择动作"]
    G --> F["F：预测动作后继状态"]
    F --> Q
    F --> G
    F --> S["用终点距离与意图偏差给候选排序"]
    S --> R["执行首动作，采集真实观测"]
    R --> A
```

## 工程实践

官方仓库提供固定 Clean150 清单和 E12 检查点。复现时需要合法取得 MP3D 场景和导航网格、V-JEPA 源码及编码器权重，并按文档安装 Habitat。先用 `--dry-run` 检查配置，再在相同任务台账上跑 1 回合后扩大到 150 回合。仓库的 MIT 许可不覆盖权重和场景的使用条款。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Prepare as prepare_evaluation.py
    participant Entry as evaluate.py
    participant Runner as Full CLI 和 closed-loop runner
    participant Policy as InJePA 规划器
    participant Env as Habitat Clean150
    Prepare->>Env: 校验场景与配置，执行准备检查
    Prepare-->>Entry: 生成 full.json
    Entry->>Runner: 选择 Full 模式并启动
    Env-->>Runner: 返回当前观测和目标图像
    Runner->>Policy: 构造候选、反馈预测并选择首动作
    Policy-->>Runner: 返回该步动作
    Runner->>Env: 执行一步并取得下一帧
    Runner-->>Entry: 将逐任务统计写入 result.json
```

## 实验与评测

| 原文 | 结果 | 评测边界 |
|---|---|---|
| 表 1 | 离线 150 个查询中，InJePA-DINOv3 的终点误差 0.2173 m、朝向误差 0.1745 rad | 离线诊断，不是闭环导航成功率 |
| 表 2 | Habitat Clean150 同用 V-JEPA：InJePA SR 65.33%、SPL 0.6147，LWM 分别为 42.44%、0.3798 | 11 栋未见建筑，150 个任务×3 种子；仿真到达半径 1 m |
| 表 3、26 | Lite3：InJePA 274/405（67.65%），LWM-CroCo 255/405（62.96%）；SPL 0.636 对 0.608 | 5 个室内场景、45 个不同任务，每任务按种子重复；0.5 m 到达半径，不是真机训练结果 |
| 表 4 | 同一检查点下，只提议 31.78%、事后用 F 评分 56.00%、仅反馈 G 59.56%、反馈 Q+G 65.33% | 同一仿真评测的反馈消融；只提议也更换了评分信号 |

## 对比

- **同编码器 vs 最强系统。** InJePA 在 V-JEPA 配置的仿真对照中明显领先，但 LWM-CroCo 的 70.22% 是表 2 总体最高。Lite3 的普通任务也由 LWM-CroCo 领先（87.56% 对 84.44%）；InJePA 的主要真机优势在目标出视野（35.56% 对 11.11%）和大绕行（57.78% 对 53.33%）。
- **计时取决于实验口径。** 附录 H 的独占 RTX 3090 单任务计时里，InJePA-VJEPA 规划中位数约 1.42 s，LWM-CroCo 约 0.36 s；这不是四足控制的端到端延迟。

## 局限

真机只验证了室内 Lite3、远程 GPU 推理和有限离散动作，以里程计和航向反馈结束动作，有外部急停。45 个任务上的重复次数不等于 405 个独立场景；未证明可在新硬件、动态人群或室外无人监管环境安全使用。延长预测不一定更好，附录显示多步潜态误差会积累。

## 结论

这篇的价值不在于“世界模型能给候选评分”，而在于让后果预测进入**候选的构造**。对需要找方向与绕行的视觉导航，值得把同编码器基线、全反馈消融与规划延迟放在一张表里一起验收。

## 关联页面

- [机器人导航流程](../methods/robot-navigation-workflow.md)：对照局部规划、控制执行与真机验收。
- [生成式世界模型](../methods/generative-world-models.md)：对照潜态预测和像素/视频预测的作用。

## 参考来源

- [论文 HTML、PDF 与证据索引](../../sources/papers/injepa-arxiv-2610-23896.md)
- [官方代码、评测资产及权重条款](../../sources/repos/zhuxun132-injepa.md)

## 推荐继续阅读

- [论文 v2 §3、附录 C/G/H](https://arxiv.org/html/2610.23896v2)：按规划、四足部署和时延三个口径读。
- [官方 Clean150 清单](https://github.com/zhuxun132/InJepa/blob/50e00404272b6044a50aa0c3e68cb71123ae9838/data/clean150_tasks.json)：检查具体场景与起止姿态，而非重新抽取任务。
