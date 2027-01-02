---
type: entity
project_id: dexwam
tags: [paper, robot-learning, tsinghua]
status: complete
updated: 2027-01-02
arxiv: "2612.09718"
project: https://zhaorw02.github.io/DexWAM/
code: https://github.com/zhaorw02/DexWAM
original:
  - ../../sources/papers/dexwam.md
sources:
  - ../../sources/papers/dexwam.md
  - ../../sources/repos/dexwam.md
  - ../../sources/sites/dexwam.md
related:
  - ../methods/macrodata-egocentric-hand-action.md
  - ../methods/uhas-unified-hand-action-space.md
summary: "§3–4 将手腕相对运动与手指动作分开建模，并把相机外参作为条件，避免把相机运动和操作者运动混作同一目标。"
authors:
  - "Ruowen Zhao"
  - "Rongxu Cui"
  - "Jingrui Pang"
  - "Zuyan Liu"
  - "Jiangfeng Liu"
  - "Jiahui Tian"
  - "Shuhe Huang"
  - "Chengwen Zhang"
  - "Chendong Xiang"
  - "Kai Ma"
  - "Hengkai Tan"
  - "Jun Zhu"
---

# 从第一视角人类数据学习通用灵巧世界动作模型 / DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data

> 署名核对（2027-01-02）：[arXiv:2612.09718v1 作者元数据](https://arxiv.org/abs/2612.09718v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§3–4 将手腕相对运动与手指动作分开建模，并把相机外参作为条件，避免把相机运动和操作者运动混作同一目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RTC | Real-Time Chunking | 跨动作块保持连续性 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 清华大学、生数科技 |
| 论文 | arXiv:2612.09718v1 |

## 核心原理

§3–4 将手腕相对运动与手指动作分开建模，并把相机外参作为条件，避免把相机运动和操作者运动混作同一目标。目标机器人后训练仍需要该机器人示范。部署侧的 RTC 用于缓解相邻动作块换块时的跳变。

```mermaid
flowchart LR
  N0["第一视角视频筛选与腕手轨迹重定向"] --> N1
  N1["分层语言标注与相机外参标记"] --> N2
  N2["视频预训练和人类动作联合预训练"] --> N3
  N3["目标机器人数据后训练"] --> N4
  N4["滚动动作专家"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as scripts/train.py 主入口
  participant S1 as dexwam.runtime.run_training 实例化模型和数据
  participant S2 as Wan22Trainer 驱动训练
  S0->>S1: 载入 Hydra 配置
  S1->>S2: 实例化模型与训练集并调用 train
```

入口：[scripts/train.py](https://github.com/zhaorw02/DexWAM/blob/223d90276946401521803f06f968d19f21507e7d/scripts/train.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 HF 文件 dexwam_pretrained.pt 是预训练权重，不代表已发布完整人类数据或所有真机任务权重。

## 评测

§5 与附录：五项真机任务使用相同的目标任务机器人数据对照 π0.5 与 OpenWAM-α；表 3 完整预训练数据在堆叠布局、翻转物体和抓取背景变化下分别达 100%、20%、40% 完整成功。超过 5 万小时属于人类数据，不是机器人示范；不同尺寸物体翻转仍难。比较数据效率时固定机器人示范数，并分开记录部分与完整成功。

## 对比与消融

表 2 的叠放对照固定 50 条机器人示范：人类数据预训练为 80%，未用人类数据预训练为 30%。这与表 3 改变布局的 OOD 对照不同；若要评估数据增益，应同时固定机器人示范数与布局。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **第一视角视频筛选与腕手轨迹重定向** 的输入条件，再对照原文结果。

- 单独记录 **目标机器人数据后训练** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [Macrodata Egocentric Hand-Action Pipeline](../methods/macrodata-egocentric-hand-action.md)
- [UHAS（Unified Hand Action Space，统一手部动作空间）](../methods/uhas-unified-hand-action-space.md)

## 参考来源

- [dexwam · papers](../../sources/papers/dexwam.md)
- [dexwam · repos](../../sources/repos/dexwam.md)
- [dexwam · sites](../../sources/sites/dexwam.md)

## 推荐继续阅读

- [DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data](https://arxiv.org/abs/2612.09718v1)
