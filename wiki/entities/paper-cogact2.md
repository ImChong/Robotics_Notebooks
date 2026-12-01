---
type: entity
project_id: cogact2
tags: [paper, vla, flow-matching, robot-manipulation, microsoft, pku, thu, ningbo-eastern]
status: complete
updated: 2026-12-01
arxiv: "2611.37948"
project: https://microsoft.github.io/CogACT2/
code: https://github.com/microsoft/cogact2
summary: "CogACT2 用相机坐标统一异构示范，并从静态图像合成几何动作监督；2.4B VLA 在仿真和多个本体的操作任务上经微调验证。"
sources:
  - ../../sources/papers/cogact2-arxiv-2611-37948.md
  - ../../sources/sites/cogact2.md
  - ../../sources/repos/microsoft-cogact2.md
original:
  - ../../sources/papers/cogact2-arxiv-2611-37948.md
---

# CogACT2：以简单视觉语言动作模型预训练实现稳健、可泛化的机器人操作

*CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation*

## 一句话定义

CogACT2 是 2.4B 参数的直接动作策略，用统一相机坐标的异构示范、ImageAct 静态图像合成监督和第一视角手部数据共同预训练视觉语言主干与流匹配动作专家。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 从视觉与指令预测机器人动作 |
| VLM | Vision-Language Model | 联合编码图像与指令 |
| EEF | End Effector | 末端执行器，以参考相机坐标表征 |
| CFG | Classifier-Free Guidance | 推理时强化语言条件的引导方式 |

## 为什么重要

它把性能问题拆成架构与监督两个变量：与 [CogACT](./paper-cogact.md) 一样保留独立动作头，但不依赖未来视频生成，主要通过动作坐标一致性和数据覆盖改善跨场景表现。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 微软亚洲研究院、北京大学、清华大学、宁波东方理工大学 |
| 论文 | arXiv:2611.37948v1，2026-11-27 |
| 主干 | RynnBrain1.1-2B 与独立动作 Transformer |
| 实验平台 | AGIBOT G1、带夹爪的 AGIBOT G2、天机 Marvin 机械臂配 WUJI-1 手；AGIBOT G1 不是 Unitree G1 |

## 核心原理与流程总览

- 对示范做清洗与时间对齐，估计和优化相机外参，把 EEF、夹爪和手部状态映射到参考相机系。统一接口有 128 维动作、148 维状态，并显式掩蔽未提供的维度；不是直接预测各本体的臂关节角。
- ImageAct 在静态图像中布置虚拟机械臂，借助深度、实例及盒标注、几何目标合成指令和末端轨迹。几何轨迹补充视觉及空间覆盖，不是已执行的接触示范。约 2400 万张筛后图像不是同规模的真机轨迹。
- 动作专家联合处理完整视觉语言 token、状态和噪声动作 token，在相机状态及流时间条件下预测干净动作块。目标盒是 ImageAct 训练辅助信号，推理不预测盒；语言 CFG 增强指令条件。

```mermaid
flowchart LR
    A["异构机器人示范"] --> D["相机坐标转换与可用维掩码"]
    B["静态图像与场景几何"] --> C["ImageAct 合成指令与轨迹"]
    C --> D
    H["第一视角人手轨迹"] --> D
    D --> E["统一训练监督"]
    I["多视图图像与语言指令"] --> V["视觉语言编码"]
    V --> F["动作 Transformer"]
    S["状态、相机与噪声动作"] --> F
    E --> F
    F --> G["流匹配动作块"]
```

## 源码运行时序图

以下对齐官方 LIBERO 公开路径，而不是推断未开放的训练入口。

```mermaid
sequenceDiagram
    autonumber
    participant E as LIBERO 评测客户端
    participant H as cogact-infer /infer
    participant S as CogACTService.step
    participant P as CogACT2.predict_action_batch
    participant F as FlowModel.sample
    Note over H,S: serve.py 校验并严格加载 checkpoint
    E->>H: 发送指令、相机图像和机器人状态
    H->>H: decode_request 校验并解码
    H->>S: 调用推理
    S->>P: 传预处理后的观测与掩码
    P->>F: 用视觉语言、状态与动作条件采样
    F-->>P: 返回标准化动作块
    P-->>S: 返回预测数组
    S-->>H: 还原尺度并整理机器人动作
    H-->>E: 返回 16 个右臂目标
    E->>E: 默认执行前 8 步后重新观测
```

## 实验与评测

| 口径 | 作者报告 |
|---|---|
| LIBERO 系列微调（表 3） | LIBERO 99.4%，LIBERO-Plus 94.6%，LIBERO-Pro 63.2% |
| RoboTwin 2.0（表 4） | 仅 clean 微调转 randomized 74.0%；clean/randomized 混合微调在两测试设置的平均 95.3%，不是同一评测口径 |
| 灵巧手真机（表 10） | WUJI-1 + Marvin：拧瓶盖 53.3%、捡扑克牌 60.0%，两项无预训练版本均为 0% |
| 模型推理（§5.2） | RTX 5090、十步流匹配、FlashAttention 和 CUDA Graph 下，动作块推理中位 93 ms；不等于完整机械臂控制回路时延 |

## 与其他工作对比

与 [π0.5](./paper-pi05-open-world-vla.md) 同样把语言视觉特征交给连续动作专家，但此文突出参考相机动作坐标与 ImageAct，不应把不同微调数据、任务协议的成功率解释成纯架构优劣。

## 工程实践

官方代码为 MIT，已公开核心推理、评测与四个面向仿真的微调检查点。先用 LIBERO 样例确认视角顺序、机器人配置、目标坐标与动作块，再运行评测；论文预训练默认动作块长度 30 与公开 LIBERO 服务的 16 步输出不能混用。详见[源码核查](../../sources/repos/microsoft-cogact2.md)。

## 局限与风险

截至 2026-12-01，预训练权重与微调代码、ImageAct 代码/数据及相机标定数据/脚本仍列在待发布项。真机是目标域微调后的结果，不能当跨本体零样本部署证据。静态图像构造的动作不能替代接触动力学数据。

## 结论

数据的坐标一致性与覆盖质量，让结构相对简单的 VLA 在多种操作评测中仍有竞争力。

- 先检查外参和动作坐标，再增加异构示范。
- 将 ImageAct 当几何辅助监督，而非接触或抓取成功标签。
- 真机优先复核微调数据、控制接口和运行延迟，不能仅看仿真分数。

## 关联页面

- [VLA 策略](../methods/vla.md)：直接动作生成方法。
- [双臂操作](../tasks/bimanual-manipulation.md)：末端接口和协作任务。
- [LIBERO](./libero-benchmark.md)：仿真评测入口。
- [CogACT](./paper-cogact.md)：前代架构对照。

## 参考来源

- [论文全文归档](../../sources/papers/cogact2-arxiv-2611-37948.md)
- [官方项目归档](../../sources/sites/cogact2.md)
- [官方源码与权重核查](../../sources/repos/microsoft-cogact2.md)

## 推荐继续阅读

- [官方评测入口](https://github.com/microsoft/cogact2/tree/main/benchmarks)
