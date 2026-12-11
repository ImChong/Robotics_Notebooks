---
type: entity
project_id: mimicphys
tags: [paper, motion-retargeting, mocap, humanoid, world-model, zju, westlake, sjtu]
status: complete
updated: 2026-12-10
arxiv: "2612.12622"
venue: "arXiv 预印本"
summary: "用可微世界模型预测冻结跟踪器会让 G1 实际走到哪里，把执行姿态和平衡误差回传给视频动捕输出头或独立 RefHead。"
original: ../../sources/papers/mimicphys_arxiv_2612_12622.md
sources:
  - ../../sources/papers/mimicphys_arxiv_2612_12622.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-supermimic.md
  - ./paper-vit-h-video-to-humanoid.md
  - ./paper-beyondretarget-monocular-humanoid.md
---

# MimicPhys：让人形视频动捕考虑实际执行｜MimicPhys: Execution-Aware Video Motion Capture for Humanoids with a Differentiable World Model

## 一句话定义

MimicPhys 不只让参考动作像视频中的人，还让固定跟踪器闭环执行后更接近同步动捕；训练时用可微世界模型把后续误差回传给较早的参考姿态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoCap | Motion Capture | 与视频同步并映射到 G1 的监督参考 |
| FK | Forward Kinematics | 关节姿态转连杆位置；局部指标用骨盆坐标 |
| DiT | Diffusion Transformer | 视频条件参考生成器的时序网络 |
| MAE | Mean Absolute Error | 关节角绝对误差的均值 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 浙江大学、西湖大学、西北工业大学、北京理工大学、华中科技大学、Rendora LLC、Xmov、上海交通大学、上海创智学院、杭州电子科技大学 |

一帧参考看起来贴合原视频，不等于当前姿态和速度下还能稳稳跟上。[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)与[全身动作跟踪](../methods/whole-body-motion-tracking.md)之间，MimicPhys 增加了对实际闭环后果的监督：某一时刻的失衡可回传到更早的指令，而不只惩罚发生错误的那一帧。

## 核心原理

1. **构造 G1 参考：** InstantHMR 的视频特征进入时序 DiT，输出根位姿及 29 个关节角，再对齐跟踪器的 50 Hz 时钟。对照的同步人体动捕映射到同一 G1 表示。
2. **先拟合动力学，再更新参考：** 在模拟器回放上用 6 步损失拟合状态转移及终止预测。引用此模型时，冻结它和跟踪器的权重，但保留梯度穿过跟踪器对未来状态产生的影响。
3. **短窗反传：** 以实际回放状态和观测历史为起点展开 20 个控制步（约 0.4 秒）。对预测到达的姿态和稳定性计算损失，并加参考锚定和首步动作约束。一轮更新只调共享的 DiT 输出层；论文还有此前独立的电机解码适配，不等于从头到尾所有部件都不训练。
4. **外接 RefHead：** 原生成器冻结；用导出的 36 维 G1 参考及帧差做时序残差适配。它可修正关节、根高度和累加的水平位移，不改根四元数。不同生成器分别训练自己的适配器，不是一个权重即插即用。

```mermaid
flowchart LR
    V["单目视频"] --> G["视频生成器或导出参考加 RefHead"]
    G --> T["冻结跟踪器"]
    T --> D["可微动态滚动 20 步"]
    D --> L["与同步动捕比姿态并检查平衡"]
    L -->|保留可微路径| G
    G --> E["用 MuJoCo Warp 独立评测"]
```

此图对应论文方法，不是源码调用时序。普通参考生成和跟踪不需要执行训练用的可微前向模型。

## 工程实践

用同一批动作、种子及初始姿态比较优化前后，记录短窗和整段的误差、提前终止以及同步时钟。若更换跟踪器或本体，需要重新检验适配收益，不能直接沿用论文排序。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

| 口径 | 作者报告 |
|---|---|
| AIST++ 通用对照 | 按动作组分割：841 训练、70 验证、451 测试；测试取中间 4 秒，全部方案用同一冻结 G1 跟踪器 |
| 表 I 的执行精度 | 骨盆局部 13 个连杆的 FK 误差 8.438 cm，对最接近的 BeyondRetarget Base（8.988 cm）低 6.1%；关节 MAE 0.1784 对 0.1843 rad |
| 表 I 的跌倒 | MimicPhys 与 InstantHMR 均为 2/451；姿态误差用各方法共有的有效帧段，跌倒率用全部片段 |
| 预测哪种修改会改善 | 20 步的局部 FK 变化方向一致率 91.4%；至 200 步不刷新状态时为 64.5%，接近 64.7% 常数基线 |
| RefHead 对照 | 对原始输出八个生成器的关节和局部 FK 均改善，平均 FK 降 0.195 cm；改与纯姿态适配器比较则有一个例外，InstantHMR 的局部 FK 反而较高 |

## 对比

- [ViT-H](./paper-vit-h-video-to-humanoid.md)用跟踪结果给参考排序；本文用可微的预测闭环直接更新参考。表 I 使用适配后的 G1 公共协议，不能拿原论文的不同设置与这一张表混排。
- [SuperMimic](./paper-supermimic.md)与本工作都用可微动力学；这里更新的是参考生成端，不是本次闭环里的冻结跟踪策略。
- 当只隔离执行梯度、保留参考和动作等约束时，验证集 FK 差的置信区间包含零。短窗及整套训练结果不能解读为每一个消融变化都已统计显著。

## 结论

最有用的启发是**先固定同一跟踪器，再同时记录参考姿态与实际执行姿态**；两种排名可能相反。

- 仿真参考质量与跌倒率分开验收，并保留相同有效前缀的误差比较。
- RefHead 是逐生成器训练的上游修正，不代替目标本体的跟踪控制器和安全验收。
- 短窗预测支持局部调整，不保证长时滚动的准确性。

## 局限与风险

主测是 G1、平地舞蹈、固定跟踪器和同一个 MuJoCo Warp 协议。真机图为定性演示，没有对应的量化硬件结果。截至核对日未找到可核实的公开实现或模型权重，不添加源码时序图，也未声称复现。

## 关联页面

- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [全身动作跟踪方法](../methods/whole-body-motion-tracking.md)
- [ViT-H](./paper-vit-h-video-to-humanoid.md) · [SuperMimic](./paper-supermimic.md)

## 参考来源

- [MimicPhys 论文原文核对](../../sources/papers/mimicphys_arxiv_2612_12622.md)

## 推荐继续阅读

- [BeyondRetarget](./paper-beyondretarget-monocular-humanoid.md)：对照直接姿态与接触预测，再回看本文同跟踪器下的误差协议。
