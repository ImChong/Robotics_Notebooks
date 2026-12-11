---
type: entity
project_id: touchwam
arxiv: "2612.09653"
project: https://touchwam.phanes-ai.com/
code: https://github.com/PhanesAI/TouchWAM
tags: [paper, hitsz, wam, tactile, manipulation]
institutions: [hitsz]
status: complete
updated: 2026-12-11
summary: "TouchWAM 统一触觉表示、手关节槽位与机械臂坐标，在 8,048 小时多源语料上训练视频、动作和触觉三流模型。首批公开数据约 1,106 小时。"
original:
  - ../../sources/papers/touchwam-arxiv-2612-09653.md
sources:
  - ../../sources/papers/touchwam-arxiv-2612-09653.md
  - ../../sources/repos/touchwam.md
related:
  - ../concepts/world-action-models.md
  - ../concepts/visuo-tactile-fusion.md
  - ../tasks/manipulation.md
  - ../methods/embodied-agent-benchmarking.md
---

# TouchWAM：通过统一表征扩展触觉灵巧操作 | TouchWAM: Unification Unlocks Scale for Tactile Dexterous World Action Models

## 一句话定义

将异构传感器、机械手和手臂的数据对齐后，用一个世界动作模型联合预测视频、动作与触觉；再研究用快速触觉反馈修正动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World Action Model | 同时建模未来世界与动作 |
| EEF | End Effector | 机械臂末端执行器，统一动作协议的重要参照 |
| DiT | Diffusion Transformer | 预测视频与动作的骨干类型 |
| FP8 | 8-bit Floating Point | 论文服务器推理优化中的低精度格式 |

## 为什么重要

合并数据的瓶颈不是凑齐更多文件，而是同一个数组元素在不同手和传感器上不一定代表同一个物理量。统一接口也不等于所有数据都有实测触觉或标定可互换。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 哈尔滨工业大学（深圳）、破晓智能（PHANES AI） |
| 作者 | Jianyi Zhou 等 |
| 论文 | arXiv 2612.09653v1 |
| 开放 | Apache-2.0 代码、四个权重仓、10 个数据子集；非全训练混合 |

## 核心原理

1. **统一三项：** 把不同触觉信号映射到手部区域 latent，把手关节对齐到解剖槽位并加掩码，把机械臂动作写进统一坐标表示。
2. **分开实测与估计：** 论文的 8,048 小时里约 529 小时有实测触觉；4,500 小时人类第一视角视频使用 TouchAnything-v2 估触，不能称为力传感采集或机器人动作示范。
3. **三流预训练与接触修正：** 视频、动作、触觉按来源具备的监督训练；论文单独分析触觉反射。做 [机器人操作](../tasks/manipulation.md) 时，应把模型预测、传感器实测与控制修正分开记录。

## 流程总览

```mermaid
flowchart LR
    A["机器人轨迹和实测触觉"] --> U["统一触觉、手槽位及机械臂坐标"]
    B["第一视角人类视频"] --> T["TouchAnything-v2 估触"]
    T --> U
    U --> P["按可用模态训练视频、动作、触觉三流"]
    P --> O["预测动作块与触觉"]
    O --> R["论文触觉反射：执行阶段用实测反馈修正"]
```

## 源码运行时序图

按 [eda9ee6](https://github.com/PhanesAI/TouchWAM/tree/eda9ee6ad61f0fa2c826a9698b379dad883d8115) 核对通用 WebSocket 同步分支；本图不把论文的专用反射路径当成所有发布权重的默认功能。

```mermaid
sequenceDiagram
    autonumber
    participant Client as 客户端
    participant Server as PolicyServer
    participant Policy as TouchWAMPolicy
    participant Exec as SyncInferenceExecutor
    participant Engine as 推理引擎
    Client->>Server: 观测与动作契约摘要
    Server->>Server: 校验请求，解包触觉字段
    Server->>Policy: 调用 predict
    Policy->>Exec: 观测条件与动作请求
    opt 动作缓冲耗尽
        Exec->>Engine: 推理生成新动作块
        Engine-->>Exec: 动作块结果
    end
    Exec-->>Policy: 动作计划与当前索引
    Policy-->>Server: 动作、坐标表示、块 ID 与偏移
    Server-->>Client: 以契约标明返回结果
```

## 实验与评测

| 范围 | 论文结果 | 限制 |
| --- | --- | --- |
| 真机主表，十任务 | 60.1% 对 OpenWAM 45.8% | 各任务等权，520 次/方法；长程子组为 33.0% |
| 独立真机触觉消融 | 实时触觉 39/80；同模型屏蔽触觉 30/80；无触觉训练 28/80 | 四个接触敏感任务，独立于主表 |
| Bench2Dex 仿真触觉对照 | 69.3% 对无触觉 63.9% | 26 项任务；不是同样的真机结果 |
| RTX 5090 优化推理 | 100.4 ms 中位数 | 视频–动作骨干，从已解码图像到 CPU 动作，不是端到端时延 |

## 结论

- **按任务确认触觉收益。** 接触敏感任务要分别比较实时触觉、带触觉训练但部署屏蔽、无触觉训练。
- **公开量和训练量分开。** README 报告首批约 1,106 小时，HF 集合实查 10 个条目；不等于公开了 8,048 小时。
- **部署先验证坐标。** 检查模型动作表示、归一化和客户端是否重复叠加位姿增量；[具身智能体评测](../methods/embodied-agent-benchmarking.md)要区分模型推理、指令发布与物理完成。

## 工程实践

从公开权重的任务/本体契约、归一化和对应数据卡开始，不混用不同来源的坐标和动作定义。核对了训推入口和发布清单，未运行 GPU、仿真或真机。

## 局限与风险

视频估触是相对信号，不替代真实接触力。公开预训练示例不含完整训练混合；多本体共享表示也不保证未见机械手无需适配、接触力受控或可直接部署。

## 与其他工作的对比

| 对比维度 | TouchWAM（本文，arXiv:2612.09653） | OpenWAM（真机主表对照） | 无触觉训练 / 屏蔽触觉消融 | 显式物理触觉传感器路线（[视触觉融合](../concepts/visuo-tactile-fusion.md)） |
|---|---|---|---|---|
| **触觉信号来源** | 视觉–触觉世界动作模型（视频估触相对信号） | 同主表对比的视觉动作世界模型基线 | 同模型屏蔽触觉或不含触觉训练 | 硬件视触觉/力矩传感器直接测量接触力 |
| **量化表现（论文报告）** | 真机十任务平均 **60.1%**（长程子组 33.0%）；Bench2Dex 仿真 26 任务 **69.3%** | 真机十任务平均 **45.8%**（520 trials/法） | 四项接触敏感任务：实时触觉 **39/80** vs 屏蔽 **30/80** vs 无触觉 **28/80**；Bench2Dex 无触觉 **63.9%** | 提供物理力反馈闭环但受传感器硬件与标定约束 |
| **部署与边界** | RTX 5090 骨干中位推理 **100.4 ms**（非端到端闭环时延） | — | — | 可用于需要绝对力控或超视距遮挡场景 |

## 关联页面

- [世界动作模型](../concepts/world-action-models.md) · [视触觉融合](../concepts/visuo-tactile-fusion.md)
- [机器人操作](../tasks/manipulation.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文核对归档](../../sources/papers/touchwam-arxiv-2612-09653.md) · [源码、数据与权重核对](../../sources/repos/touchwam.md)

## 推荐继续阅读

- [TouchWAM 官方项目](https://touchwam.phanes-ai.com/) · [权重](https://huggingface.co/collections/PHANES-AI/touchwam-models) · [数据](https://huggingface.co/collections/PHANES-AI/touchwam-datasets)
