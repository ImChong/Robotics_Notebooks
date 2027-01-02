---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2504.19077"
venue: "CVPR 2025 Workshop (DDADS)"
summary: "comma.ai 训练未来锚定世界模型，策略在自采闭环模拟轨迹上学习恢复行为。"
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ./commaai-openpilot.md
original:
  - ../../sources/papers/sun_awesome_wm_2504_19077_learning-to-drive-from-a-world-model.md
sources:
  - ../../sources/papers/sun_awesome_wm_2504_19077_learning-to-drive-from-a-world-model.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
authors:
  - "Mitchell Goff"
  - "Greg Hogan"
  - "George Hotz"
  - "Armand du Parc Locmaria"
  - "Kacper Raczy"
  - "Harald Schäfer"
  - "Adeeb Shihadeh"
  - "Weixing Zhang"
  - "Yassine Yousfi"
---

# Learning to Drive from a World Model

**Learning to Drive from a World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 454/571** 篇，分组 **82 Autonomous Driving**。保留清单坐标，并升级为独立论文深读页。

**一手资料：** [arXiv](https://arxiv.org/abs/2504.19077) · [全文](https://arxiv.org/html/2504.19077v1) · [CVPR Workshop PDF](https://openaccess.thecvf.com/content/CVPR2025W/DDADS/papers/Goff_Learning_to_Drive_from_a_World_Model_CVPRW_2025_paper.pdf) · [作者博客](https://blog.comma.ai/mlsim/) · [下游 openpilot](https://github.com/commaai/openpilot)

> 署名核对（2027-01-02）：[arXiv:2504.19077v1 作者元数据](https://arxiv.org/abs/2504.19077v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

用真实驾驶片段训练视频模拟器和参考轨迹头，策略闭环交互产生自己的训练状态，并学习恢复至合理驾驶轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 处理行为克隆偏离专家分布后误差积累：训练时让当前策略在自己产生的状态重新接受监督。
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["人类驾驶数据<br/>图像 + 全局位姿（MSCKF）"] --> B["驾驶模拟器 = 状态生成器 + 动作真值源"]
    B --> C["状态生成：重投影模拟<br/>深度图 + 位姿重渲染"]
    B --> D["状态生成：世界模型<br/>VAE 编码 + DiT 扩散 · 位姿作条件"]
    B --> E["动作真值：未来锚定 Plan Model<br/>Plan Head 预测轨迹"]
    E --> F["Vehicle Model 求逆<br/>轨迹映射为曲率与加速度动作"]
    G["策略 π：FastViT 特征提取器<br/>+ 信息瓶颈（加噪限信息量）"] --> H["Transformer 时序模型<br/>输出下一动作"]
    H -->|动作经 Vehicle Model 变位姿| C
    H -->|动作经 Vehicle Model 变位姿| D
    C --> I["actor 并行 rollout<br/>观测、动作、真值动作"]
    D --> I
    F --> I
    I --> J["learner 学习预测 Plan Model 动作"]
    J -->|参数服务器下发新策略| G
    H --> K["MetaDrive 闭环测试 · openpilot 实车 ADAS"]
```

图依据：论文 §2 问题形式化、§3 重投影模拟、§4 世界模型模拟、§5 策略训练 / Fig. 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 454/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | CVPR 2025 Workshop / arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.19077> |

## 核心机制（归纳）

机构 comma.ai；作者 Mitchell Goff、Greg Hogan、George Hotz、Armand du Parc Locmaria、Kacper Raczy、Harald Schäfer、Adeeb Shihadeh、Weixing Zhang、Yassine Yousfi；arXiv v1 2025-04-27。

策略输出曲率和纵向加速度；车辆动力学将动作变成自车位姿，再由模拟器生成观测。论文提出未来锚定 Plan Model，以记录中的未来观测和位姿为条件给当前模拟状态预测恢复参考，再由车辆模型逆映射求得监督动作。与仅依据图像重投影的模拟器相比，学习视频模型可表达场景变化，但仍有反事实误差和生成漂移。

世界模型使用预训练 Stable Diffusion VAE（128×256 图像、8×8 压缩、4 latent channels），5Hz 数据、过去 2 s 加固定 1 s 的未来锚点，预测 10 s 轨迹。DiT 帧内全注意力、按帧因果掩码；由于真实未来锚点被放在序列前部，仅计算顺序因果，不是可在线获取未来。训练使用 rectified flow 与五假设 Laplace 计划损失，默认 500M DiT / 400k 分钟片段（对照 250M/1B 和 100k/200k）、15 步 Euler 采样。约 30% 样本给历史加噪以减轻逐帧漂移。±0.5m 扰动测试中世界模型未完全模拟指定偏移。

驾驶策略使用冻结 FastViT 特征提取器与近 2 s 历史时序模型，通过约 700 bit 信息瓶颈压制重投影瑕疵捷径。并行 actor 采轨迹，由 learner 使用世界模型参考动作监督更新。论文中的 on-policy learning 是自采状态上的监督学习，区别于 1.0 的 TD3 RL 后训练。

## 评测与指标

| 表 2（MetaDrive / 保留集 1,500 片段） | Off-policy | 重投影模拟 On-policy | 世界模型 On-policy |
|---|---:|---:|---:|
| 车道中心收敛 | 5/24 | 24/24 | 24/24 |
| 换道完成 | 8/20 | 20/20 | 19/20 |
| 开环轨迹 MAE | 0.361 | 0.369 | 0.394 |

表 3：约 500 用户、约两个月，重投影与世界模型分别 47,047/40,026 次行程；辅助开启时间比例 27.63%/29.92%，距离比例 48.10%/52.49%。是 L2 使用指标，不是碰撞率。真实车当时横向为端到端策略、纵向仍是经典 ACC，不是 1.0 双向学习。

## 与其他工作对比

- [openpilot 1.0](./commaai-openpilot.md) 扩大模型、采用 TD3 变体并引入蒸馏，学习横纵向目标；仍保留控制器和独立安全机制。
- 重投影受静态场景、遮挡、光照及有限平移范围约束；未来锚定视频模型有模拟恢复能力但仍非道路安全证明。仿真、水平方向误差、真实 L2 使用各有不同口径。

## 结论

**这篇论文把生成式世界模型作为离线训练环境与参考动作来源；真实驾驶策略不访问未来锚点。** 更低开环预测 MAE 不代表更高闭环完成率；L2 辅助使用比例也不是无人驾驶安全证明。

## 工程实践

- **复现边界：** 未发现原始 2025 论文完整独立训练实现；后续 1.0 官方公开世界模型包、作者训练示例见 openpilot 节点，不能用后续示例冒充原论文实现。

### 源码运行时序图

**不适用**：已核对 arXiv:2504.19077 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 离线模拟未来锚点不能当成实车输入。
2. 世界模型视觉质量、位姿一致性与策略执行各自评价。
3. MetaDrive 仿真与 L2 使用比例的分母不可混合。

## 关联页面

- [openpilot 1.0](./commaai-openpilot.md) · [世界模型纵深路线](../../roadmap/depth-wam.md)

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2504_19077_learning-to-drive-from-a-world-model.md`](../../sources/papers/sun_awesome_wm_2504_19077_learning-to-drive-from-a-world-model.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2504.19077>
- [arXiv PDF](https://arxiv.org/pdf/2504.19077)：2026-12-23 通读 v1 正文 §1–6、图表与参考文献；无独立附录章节。补查 [作者技术博客](https://blog.comma.ai/mlsim/) 全文

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2504.19077)
