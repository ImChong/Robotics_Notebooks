---
type: entity
project_id: m2adaptvla
tags: [paper, vla, contact-rich-manipulation, test-time-adaptation, x-square-robot, cqu, ustc, edinburgh]
status: complete
updated: 2026-12-10
arxiv: "2611.34560"
project: "https://tlf-tlf.github.io/M2AdaptVLAPage/"
summary: "M²AdaptVLA 同时读视觉快权重记忆与腕部力/力矩历史，用动作与未来受力联合去噪，并凭真机测量对末步做轻量在线适配。"
original: ../../sources/papers/m2adaptvla_arxiv_2611_34560.md
sources:
  - ../../sources/papers/m2adaptvla_arxiv_2611_34560.md
  - ../../sources/sites/m2adaptvla-project.md
related:
  - ../methods/vla.md
  - ../methods/direct-force-feedback-control.md
  - ./cn-os-wall-x.md
  - ./paper-robottt-test-time-training-vla-context.md
---

# M²AdaptVLA：多模态记忆与预测式测试时适配 / Multimodal Memory-Augmented Vision-Language-Action Model with Predictive Test-Time Adaptation

## 一句话定义

将视觉历史和腕部力/力矩按任务阶段融合，在同一去噪过程中预测动作和未来受力。实测受力和预测对不上时，只重放最后一个去噪步来更新少量适配器，影响下一次决策。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 由视觉、指令与本体状态生成控制动作 |
| TTT | Test-Time Training | 在线写视觉快权重的内循环，不等同于受力预测驱动的 LoRA 更新 |
| TCN | Temporal Convolutional Network | 因果卷积编码有时间顺序的受力历史 |
| FIFO | First-In, First-Out | 有限容量的视觉条目队列 |
| LoRA | Low-Rank Adaptation | 基础权重冻结时，按实测受力误差更新低秩适配器 |

## 为什么重要

重复按压、长流程中记住初态、建立或解除接触，需要视觉和受力的不同证据。即使策略能看到当前受力，接触几何改变仍可能让训练时的动作–受力关系失效；主动预测下一段受力提供了一种不需要新增动作标签的在线误差信号。

## 核心原理

1. **有状态的视觉 FIFO。** 视觉 token 更新多头快权重 MLP；把其历史读出与当前帧特征门控融合后记入 FIFO。当前决策只读当前特征与旧 FIFO，新条目供下次决策；默认最多五条历史、1,050 个历史 patch token，另有 210 个当前 token。早期提示可能经后续条目留下，但不能据此重建已淘汰帧。
2. **受力历史由任务上下文调节。** 双腕各六轴，按动作步采样 10 组、缺失数据加掩码。因果 TCN 保留时序；每个全注意力层从指令、视觉与本体条件得到门控 token，缩放动作专家读取受力历史的交叉注意力残差。
3. **联合去噪与预测式适配。** 预测 32 步动作及对应受力，每轮执行前 16 步。传感器测到可信、同步的实际力/力矩后，将其与同一已执行步的预测值比较，只重放终步并更新前四层 VLM 与动作专家 LoRA；快权重、视觉 FIFO 不在此梯度路径内。

## 流程总览

```mermaid
flowchart LR
  A["当前视觉、本体与指令"] --> B["读取前一次写入的视觉 FIFO"]
  A --> S["更新快权重并写入当前视觉条目"]
  S -->|"下一轮可见"| B
  W["双腕受力历史"] --> G["因果 TCN 和上下文门控"]
  B --> G
  B --> D["动作与未来受力联合去噪"]
  G --> D
  D --> E["执行前半段动作，采集同步受力"]
  E --> L["选取合格样本，重放末步更新 LoRA"]
  L -->|"后续决策"| D
```

## 工程实践

附录擦板协议在执行第 4、8、12、16 步取检查时刻，左右腕独立判定每组六轴是否齐全、数值有限、已到达且时间戳在完成前 8 ms 内；没有合格样本则跳过更新。配置应核对统一坐标、训练归一化和缓存幂等性；图像和受力不同步时不要强行用错步读数监督。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 自变量机器人、重庆大学、中国科学技术大学、爱丁堡大学 |
| 基座与硬件 | WALL-X / Qwen3.5，TeleTwin Desktop 和天机双臂，三视角图像及双腕六轴测量 |
| 原文 | [arXiv:2611.34560v1](https://arxiv.org/html/2611.34560v1) · [作者项目](https://tlf-tlf.github.io/M2AdaptVLAPage/) |

## 实验与评测

| 条件 | 作者报告 | 解读 |
|---|---|---|
| 八任务主结果（表 1） | 整任务均分 82.71%，π-Mem 为 51.25%，差 31.46 个百分点 | 共 5,953 条示范；Open Safe 30 次、其余各 20 次，均分不按试验次数加权 |
| 视觉记忆与受力门控（表 2、3） | TTT bank 对比 Frame Bank：逐键平均 69.7% 对 34.0%，抽屉回忆 90% 对 70%，按钮顺序 80% 对 50%；上下文门控阶段均分 79.6%，直接输入动作专家 69.4% | 逐键均分、整任务和所有阶段均分是不同分母；后加联合预测后阶段均分为 83.3% |
| 擦板接触变化（表 4、7） | 固定 / 前四层适配 / 全 24 层适配的两条件均分 85.0% / 97.5% / 87.5%；两适配平均更新 159.5 / 267.7 ms | 每条件每策略 20 次。单 RTX 5090 耗时不含传感、执行及下一轮动作生成 |
| 插接高度变化（附录 D、表 8） | 固定 / 前四层 / 全层为 75% / 85% / 70% | 每配置 20 次，在作者特定抬高条件上评估 |

## 与其他工作对比

- [RoboTTT](paper-robottt-test-time-training-vla-context.md) 将快权重用于动作专家特征；本文同 WALL-X 基座的 RoboTTT-style 消融与本文的视觉编码快权重 + 独立 FIFO 在写入位置和时间上不同，不能把消融视为复现另一篇全部系统。
- [ForceWAM](paper-forcewam.md) 提供另一种用预测建模接触的思路；本文部署信号是同步实测腕部力/力矩与已执行步预测之间的误差，且只更新低秩权重，而不把预测力当成实测反馈。

## 结论

把接触预测用于更新策略，关键是把误差归在对应的已执行动作，而非笼统地拿当前受力训练。

- 分别监控任务进度、单步接触合规、整体成功率和闭环延迟。
- 测试小范围适配和固定策略，不能假定更新更多层更鲁棒。
- 把观测丢失与有效零力区分开；按回合隔离视觉临时状态和在线优化状态。

## 局限与风险

视觉和受力双记忆增加整体推理成本；适配只针对论文验证的接触变化，不能外推长期运行、任意负载或稳定性保障。**源码运行时序图不适用：** 截至 2026-11-29，作者公开项目和演示，未核实专用可运行代码、权重或示范下载。上图是论文机制图。

## 关联页面

- [VLA](../methods/vla.md)：语言、观测与动作流的部署接口。
- [直接力反馈控制](../methods/direct-force-feedback-control.md)：区别高频接触闭环与基于预测误差的策略适配。
- [WALL-X](cn-os-wall-x.md)：本论文所用的预训练基座。
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文与协议归档](../../sources/papers/m2adaptvla_arxiv_2611_34560.md)
- [项目及开放状态归档](../../sources/sites/m2adaptvla-project.md)

## 推荐继续阅读

- [作者项目与对照视频](https://tlf-tlf.github.io/M2AdaptVLAPage/)
