---
type: entity
project_id: zeta0
arxiv: "2611.29277"
project: https://chenyizhi123.github.io/zeta0-project/
code: https://github.com/chenyizhi123/Zeta0
status: complete
updated: 2026-12-03
tags: [paper, wam, vla, humanoid, whole-body-control, tongji, shanghai-innovation-institute, sjtu, zju, fudan, ustc]
summary: "ζ0 将未来视觉与实测关节轨迹编码到同一隐空间，用双响应传递让因果预测保留对动作生成有用的信息。"
original:
  - ../../sources/papers/zeta0_arxiv_2611_29277.md
sources:
  - ../../sources/papers/zeta0_arxiv_2611_29277.md
  - ../../sources/sites/zeta0.md
  - ../../sources/repos/zeta0.md
  - ../../sources/datasets/zeta0-real-dataset.md
related:
  - ../concepts/world-action-models.md
  - ../methods/action-chunking.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./nvidia-sonic.md
  - ./paper-humanoidarena.md
---

# ζ0：面向人形控制的场景与身体联合前瞻世界动作模型 | ζ0: A Framework for World Action Models with Joint Scene and Body Foresight in Humanoid Control

## 一句话定义

ζ0 用因果模型同时预测未来视觉特征和实测身体运动，让 VLA 在生成下一段动作前拥有对场景与身体如何变化的估计。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 未来状态预测与动作生成耦合的模型 |
| VLA | Vision-Language-Action | 从视觉和语言条件到机器人动作的策略 |
| EMA | Exponential Moving Average | 用滑动更新的编码器产生稳定的预测目标 |
| RTC | Real-Time Chunking | 保留已承诺的动作前缀，再生成可更新的后缀 |
| RMSE | Root Mean Square Error | 此处用于衡量预测关节角与实测的偏差 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 同济大学、上海创智学院、上海交通大学、上海大学、浙江大学、复旦大学、中国科学技术大学、联想集团 |
| 作者 | Yizhi Chen、Zhanxiang Cao（共同一作）、Yue Gao（通讯）等 22 位作者 |
| 主论文 | [arXiv:2611.29277v1](https://arxiv.org/abs/2611.29277v1)，2026-11-22 |
| 评测平台 | HumanoidArena 与 Unitree G1 真机；底层执行复用 GEAR-SONIC |

## 为什么重要

第一视角可以看见箱子和桌面，却不一定看见机器人自身的腿和腰。控制命令也不同于真正发生的身体运动：接触、平衡和底层跟踪都会让两者产生差异。ζ0 将实测轨迹和视觉变化一起建模，再检验预测能否让策略做出与看到真实未来时相近的动作响应。对[人形移动操作](../tasks/loco-manipulation.md)而言，这是连接短时预测与[全身运动跟踪](../methods/whole-body-motion-tracking.md)的一种方法，而非替代底层控制。

## 核心原理与流程

1. **训练目标。** 在线编码器压缩未来视觉特征与带时间戳的实测关节序列，EMA 编码器给出稳定目标；读出器重建视觉特征与身体轨迹。身体目标不是关节命令，也不只取每组终点。
2. **共享预测器。** prior 读当前视觉语言上下文、本体状态与已承诺前缀；world 训练分支额外读取示范的未来动作。在同一预测器上交替训练，实际执行策略始终用 prior。
3. **双响应传递。** 在同一噪声动作、流时间和掩码下，让教师和执行策略分别读取预测隐变量，匹配教师读取真实未来时的流匹配速度场。响应损失中的两个读出器参数不更新，梯度经预测隐变量进入预测路径；教师与执行策略另外通过各自的动作损失训练。
4. **部署。** 每个动作块只计算一次确定性的 prior，再执行动作流积分；固定前缀、更新后缀。真实未来编码、教师和 world 分支不随控制循环运行。

```mermaid
flowchart LR
    A["当前观测、指令与已承诺前缀"] --> P["共享预测器：因果 prior"]
    A --> W["共享预测器：训练用 world"]
    U["训练示范的未来动作"] --> W
    R["录制的未来视觉与实测关节"] --> E["在线编码器与 EMA 目标"]
    E --> D["视觉特征与关节轨迹重建"]
    E --> T["教师参考动作响应"]
    E --> L["未来隐变量监督"]
    W --> L
    P --> L
    P --> X["教师读出与执行策略读出"]
    T --> M["双响应传递：仅训练预测路径"]
    X --> M
    P --> G["执行策略：生成动作块后缀"]
    G --> S["底层控制与回读下一帧"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as mock_g1_client
    participant H as MeasuredHistory
    participant Q as AbsoluteActionQueue
    participant I as in_process_infer
    C->>H: 写入合成状态并按锚点对齐
    C->>Q: snapshot 取得版本和已承诺前缀
    C->>I: 送入图像、状态、序号和前缀
    I->>I: 校验请求并生成合成后缀，保留前缀
    I-->>C: 返回动作块与协议字段
    C->>Q: install 检查并装载动作块
    loop 模拟控制时钟的 6 个 tick
        C->>Q: pop 取出到期动作
    end
    C->>C: 写入审计记录
```

这是固定上游提交中已运行的无硬件路径。真机运行改由部署服务生成后缀；此测试未加载模型或向控制器发命令。队列的六个模拟 tick 不等于论文真机每块执行的 24 步。

## 工程实践

- **动作块接口。** 对照[动作分块](../methods/action-chunking.md)：论文附录 B 的真机协议是 50 Hz 下规划 30 步、执行 24 步并保留后 6 步。发布仓库另有 30 Hz 宿主配置，复现前按训练数据、导出清单与客户端匹配频率和块长。
- **数据接口。** 真机发布版是三个 RGB 视角、逻辑状态 41 维和动作 76 维；其中 64 维 SONIC 运动 token 不是关节角。论文仿真使用另一套 64 维状态和 40 维动作接口。50 Hz 的两个 ZIP 保留身手分栏，按各自元数据读入。
- **复现路线。** 源码已公开采集、训练、导出和 RTC 部署入口。独立 CPU mock 实测 12/12 块入队；未跑正式模型、GPU 或 G1。数据卡仍标记许可及视觉内容授权待定，不将其归为已授权再分发的数据。

## 评测与对比

| 论文评测 | 底座 | ζ0 | 协议 |
|---|---:|---:|---|
| HumanoidArena，Ψ0 | 44.8% | 63.6% | 7 项联合策略、每项 60 回合 |
| HumanoidArena，GR00T N1.7 | 70.5% | 79.5% | 同上，每个设置单一训练随机种子 |
| Unitree G1，Ψ0 | 61.7% | 78.3% | 6 项分别训练，每项 10 次 |
| Unitree G1，GR00T N1.7 | 75.0% | 85.0% | 同上，51/60 |

- 双响应传递消融使两种底座均值分别降低 5.5 和 4.5 个百分点；取消未来条件对 Ψ0 影响最大，取消身体预测则对 GR00T N1.7 影响最大。
- Ψ0 版在 +0.6 秒的 29 关节 RMSE 为 4.53°，保持当前姿态基线为 9.36°。这是七条仿真 rollout 共 526 个重叠预测窗口，不是 526 次独立真机试验。

## 结论

ζ0 的实质是让短时未来预测能被策略用来生成动作，并用两个同条件对照检验这一点。

1. 复现实验优先配对同底座的有/无 ζ0，分别记录去掉身体预测与去掉预测条件的结果。
2. 记录各相机时间偏移、实测关节与动作块时间戳；用保持姿态作为最低预测基线。
3. 延迟比较要分开模型计算、相机、传输、控制器和块切换，避免把前向耗时当端到端控制周期。

## 局限与风险

- 真实机器人按任务分别训练，六项各 10 次，不证明一个检查点可跨任务泛化。仿真训练单种子，不能由评测回合数推出跨种子稳健性。
- 关节预测统计不含根位姿，场景特征也不是显式碰撞几何；不把二者当成避碰或安全保证。
- 论文 Ψ0 的 212 ms 是指定协议下无前缀的模型侧均值，不含采集、联网和 SONIC。仓库另列未训练的 GR00T N1.7 适配器回环测量，不能直接横比。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md) · [HumanoidArena](./paper-humanoidarena.md) · [NVIDIA SONIC](./nvidia-sonic.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md) · [人形移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [完整论文归档](../../sources/papers/zeta0_arxiv_2611_29277.md)
- [官方项目页归档](../../sources/sites/zeta0.md)
- [官方实现归档](../../sources/repos/zeta0.md)
- [真机数据归档](../../sources/datasets/zeta0-real-dataset.md)

## 推荐继续阅读

- [原文图 2 与附录 A–D](https://arxiv.org/html/2611.29277v1)，对照优化目标、推理时序和逐任务结果。
- [Zeta0 v0.2.0](https://github.com/chenyizhi123/Zeta0/releases/tag/v0.2.0)，对照发布范围与运行环境。
