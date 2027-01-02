---
type: entity
project_id: diver-ad
arxiv: "2507.04049"
doi: "10.1109/TPAMI.2026.3708096"
venue: "IEEE TPAMI 2026"
code: https://github.com/adept-thu/DIVER
weights: https://huggingface.co/ZI-YING/DIVER_NuScenes
authors: [Ziying Song, Lin Liu, Hongyu Pan, Bencheng Liao, Mingzhe Guo, Lei Yang, Yongchang Zhang, Shaoqing Xu, Caiyan Jia, Yadan Luo]
institutions: [bjtu, yanshan-university, horizon-robotics, ntu, umac, university-of-queensland]
tags: [paper, autonomous-driving, diffusion, reinforcement-learning, planning, multimodal, grpo]
status: complete
updated: 2027-01-02
summary: "DIVER（TPAMI 2026）通过场景条件扩散、多参考轨迹匹配与强化学习改善端到端驾驶规划的单模态坍塌；当前公开代码中的奖励重建加权不等同于论文完整 GRPO，需审慎复现。"
sources:
  - ../../sources/papers/diver-arxiv-2507-04049.md
  - ../../sources/repos/diver.md
original:
  - ../../sources/papers/diver-arxiv-2507-04049.md
related:
  - ./paper-sparsedrive.md
  - ./paper-diffusiondrive.md
  - ./paper-momad.md
  - ../methods/diffusion-policy.md
  - ../methods/reinforcement-learning.md
  - ./painode-104-bench2drive.md
  - ./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md
---
# DIVER · Reinforced Diffusion Breaks Imitation Bottlenecks in End-to-End Autonomous Driving

## 一句话定义

北京交通大学、燕山大学、地平线、南洋理工大学、澳门大学、昆士兰大学联合提出的多模态驾驶规划框架。通过 PADG 场景条件扩散生成多条可选轨迹，使用多参考 GT 和论文中的 GRPO 强化优化缓解单条专家轨迹导致的模式集中。正式发表于 [IEEE TPAMI 48(11), 13856–13872 (2026)](https://doi.org/10.1109/TPAMI.2026.3708096)。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PADG | Policy-Aware Diffusion Generator | 场景条件扩散轨迹生成器 |
| IL | Imitation Learning | 模仿学习 |
| RL | Reinforcement Learning | 强化学习 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| GT | Ground Truth | 专家参考轨迹 |
| PDMS | Predictive Driver Model Score | NAVSIM 综合评分 |
| EPDMS | Extended Predictive Driver Model Score | NAVSIM v2 扩展评分 |
| DS / SR | Driving Score / Success Rate | 驾驶得分、成功率 |

## 为什么重要

扩散模型具有多模态表示能力，但单示范监督可能使不同候选集中在相同位置。DIVER 将训练目标从只追踪唯一 GT 改为兼顾任务收益与合理多样性。工程启发是分开评价候选覆盖和最终选择，不能把较大离散度当作安全或成功。

## 核心机制

```mermaid
flowchart LR
 A["多相机/场景观测"] --> B["感知、地图和参与者预测"]
 B --> C["PADG：轨迹沿线投影视觉特征"]
 D["六个锚点及加噪轨迹"] --> C
 C --> E["条件解码与多模态候选"]
 F["训练：专家与多参考轨迹"] --> G["匈牙利匹配损失"]
 E --> G
 E --> H["训练：多样性、安全、一致性、车道奖励"]
 G --> I["论文：IL + GRPO"]
 H --> I
 E --> J["推理：候选评分择优"]
```

- TrajPooler 把经过累计求和的二维轨迹采样并按相机内外参投影至多尺度图像特征，再与 agent/map/anchor 做注意力融合。
- 训练多参考轨迹与预测模式一对一匹配；六个生成锚点不是固定候选库。论文 Eq.13–22 是匹配和 GRPO 组合训练，依组内优势调整候选分布。推理不能直接使用未来真实 GT。
- 多样性指标 Eq.23–24 是每时刻候选平均两两距离除以平均向量幅值，截断至1。它与 L2、碰撞率、闭环任务结果互补。仅提高离散度不保证动作合理。

## 关键结果

| 条件 | DIVER | 对照 |
|---|---|---|
| Bench2Drive base、SparseDrive 底座 | DS49.21；SR21.56%；Div.0.35 | DS44.54；SR16.71%；Div.0.21 |
| NAVSIM v1 navtest | PDMS88.3 | TransFuser84.0；GoalFlow90.3 |
| NAVSIM v2 navtest | EPDMS82.2 | TransFuser76.7；DiffusionDriveV2 85.5 |
| nuScenes 开环 | 平均 Div.0.21；碰撞0.07% | DiffusionDrive0.15、0.08%；SparseDrive0.13、0.08% |

表1 的 SR 绝对 +4.85pp、相对 +29.02%；表5 的 0.21 对 0.15 是 +40%，原文写 +61.5% 对应的是 SparseDrive 0.13。表6 Adv-nuSc 1s 碰撞 DIVER0.033%、SparseDrive0.029%，不能称全部时域均最佳。以原表为准。作者训练使用 8×RTX4090；消融报告 41 FPS，并非真实车辆控制频率。

## 源码运行时序图

以下按公开入口和代码真实调用绘制，**不是论文 GRPO 的等价实现**。

```mermaid
sequenceDiagram
 autonumber
 participant T as dist_train / DIVER config
 participant H as DriveStyleMotionPlanningHead
 participant Q as noisy anchors / scene fusion
 participant S as PlanningTargetDriveStyle
 participant R as diff_PPO_loss_planning
 participant D as HierarchicalPlanningDecoderDiff
 T->>H: motion/scene tokens, data
 H->>Q: forward: 加噪、条件交互
 Q-->>H: diff_prediction / diff_classification
 H->>R: loss: public reward-weighted loss
 R->>S: sample and regression targets
 S-->>R: 监督目标与权重
 R-->>T: loss dict
 H->>D: post_process / decode
 D-->>T: selected planning
```

公开两分支均可见 reward 计算在 no_grad 内，地图奖励固定为1，乘重建损失，不含论文 GRPO 的比率与 KL 逻辑。main forward 尚有 debugger 断点。以上为静态源码核查，不说明训练已跑通。

## 工程实践

- [代码 main](https://github.com/adept-thu/DIVER) 与 [nusc](https://github.com/adept-thu/DIVER/tree/nusc) 分支不同；[Bench2Drive 权重](https://huggingface.co/ZI-YING/DIVER_Bench2Drive) 和 [nuScenes 权重](https://huggingface.co/ZI-YING/DIVER_NuScenes) 分别约1.10 GB，许可未声明，未下载运行。
- Bench2Drive CARLA0.9.15；nuScenes torch1.11/CUDA11.3、mmcv CUDA 扩展和聚类 anchors。公开 nusc 根 MIT，main 无整体许可；公开路径存在文档与文件树不一致，不能保证一键复现。
- 仅 26 个实际 Python 文件 AST、5 项论文公式合成校验及表格重算；没有训练、模型推理、车辆部署或完整论文复现。

## 局限与风险

- 正确选轨仍是论文明确未决问题，夜间和长尾场景失败；无实车道路测试及安全认证。
- NAVSIM 是日志/预测模型评估，Bench2Drive 是 CARLA 闭环，nuScenes 是开环；不能把这些成功率当实车事故风险。
- 公开代码是部分实现；当前版本未找到完整 GRPO/PDMS 训练路径、NAVSIM 专用实现。单专家条件退化的理论分析不能泛化成所有 IL 必然模式坍塌。

## 关联页面

- [SparseDrive](./paper-sparsedrive.md)、[DiffusionDrive](./paper-diffusiondrive.md)、[MomAD](./paper-momad.md)：稀疏场景、截断扩散与时序一致性。
- [Bench2Drive](./painode-104-bench2drive.md)、[NAVSIM](./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md)：不同仿真评测协议。
- [Diffusion Policy](../methods/diffusion-policy.md)、[强化学习](../methods/reinforcement-learning.md)：生成策略与回报优化。

## 参考来源

- [17 页公开 v5 全文与出版信息精读](../../sources/papers/diver-arxiv-2507-04049.md)
- [官方源码分支、权重、实现差异核查](../../sources/repos/diver.md)

## 推荐继续阅读

从 [DiffusionDrive](./paper-diffusiondrive.md) 的截断扩散推理，再读 [强化学习](../methods/reinforcement-learning.md) 对生成策略的优化与 [MomAD](./paper-momad.md) 的跨周期稳定性。
