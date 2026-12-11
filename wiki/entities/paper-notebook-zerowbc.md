---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2603.09170"
summary: "ZeroWBC 把\"教人形机器人做事\"的重心从昂贵的真机遥操作搬到几乎免费的人类第一人称视频——它不靠重定向把人体动作硬塞进机器人，而是直接训练一个视触运动（visuomotor）策略，从第一视角图像 + 少量机载本体感觉，端到端地输出全身关节命令；\"Zero\"指的是大规模真机遥操作上的\"近零\"依赖，由此让机器人学到坐下、踢、迈步、伸手等多样的\"自然交互\"行为，而不是被现有方法卡死在僵硬的步态模板里。"
original: ../../sources/papers/humanoid_pnb_zerowbc.md
sources:
  - ../../sources/papers/humanoid_pnb_zerowbc.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# ZeroWBC

**ZeroWBC: Learning Natural Visuomotor Humanoid Control Directly from Human Egocentric Video** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：04_Loco-Manipulation_and_WBC）。本页为 **清单索引实体**，链向深读笔记与原始论文；详细机制待从笔记消化后补充。

## 一句话定义

ZeroWBC 把"教人形机器人做事"的重心从昂贵的真机遥操作搬到几乎免费的人类第一人称视频——它不靠重定向把人体动作硬塞进机器人，而是直接训练一个视触运动（visuomotor）策略，从第一视角图像 + 少量机载本体感觉，端到端地输出全身关节命令；"Zero"指的是大规模真机遥操作上的"近零"依赖，由此让机器人学到坐下、踢、迈步、伸手等多样的"自然交互"行为，而不是被现有方法卡死在僵硬的步态模板里。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 列入 Paper Notebooks 策展清单，便于与全库 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 及分类父节点交叉检索。
- 深读笔记提供比摘要更贴近实现的阅读路径，适合作为后续 ingest 深化起点。

## 流程总览

```mermaid
flowchart TD
    D1["数据：Nymeria (300h 第一人称视频 + 动作 + 文本)<br/>HumanML3D<br/>自采 5 小时第一人称数据 (胸前 GoPro + MoCap 服)"] --> T["3.2 Motion Tokenizer<br/>SMPL 动作 → VQ-VAE → 离散 motion token"]
    T --> F["3.3 微调 Qwen2.5-VL-3B<br/>阶段 1：公开 image-text-motion 数据<br/>阶段 2：自采第一人称数据（仅微调 LM decoder）"]
    I["初始第一人称图像 + 语言指令"] --> G["Stage 1 运动生成：VLM 自回归一次性预测<br/>完整未来 motion token（开环）"]
    F --> G
    G --> DEC["VQ-VAE Decoder → 连续人体全身动作 (SMPL)"]
    DEC --> RT["重定向到 Unitree G1<br/>参考动作 m_ref = (q_ref, q̇_ref)"]
    DEC --> K["关键部位轨迹 g_inter<br/>(root / 双腕 / 双脚 的位置、速度，root 角速度)"]
    RT --> P["Stage 2 通用交互跟踪策略 (RL)<br/>目标 G = (g_inter, m_ref)"]
    K --> P
    C["训练：自适应动作调度 + 渐进难度课程<br/>+ 未来动作编码 + 非对称 PPO<br/>交互导向跟踪奖励"] -.-> P
    P --> J["G1 机载计算机输出关节命令"]
    S["部署：G1 发送初始图像到外部 RTX 4090 服务器<br/>服务器运行 VLM 生成并重定向"] -.-> G
```

图依据：论文 §3（Fig. 1 / Fig. 2 ZeroWBC 架构；3.1–3.4）与附录 D 真机部署

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video.html> |
| arXiv | <https://arxiv.org/abs/2603.09170> |

## 实验与评测

- 本页为 **策展清单索引** 摘要；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**ZeroWBC 赌的是数据来源而不是网络结构：用几乎免费的人类第一人称视频替代昂贵的真机遥操作，并绕开重定向这条中间路径，直接端到端学一个视触运动策略。**

- 关键取舍是 **不做重定向**：不把人体动作硬塞进机器人形态，而是从第一视角图像 + 少量机载本体感觉直接输出全身关节命令，代价是策略必须自行消化人机形态差异。
- 「Zero」指的是对大规模真机遥操作的 **近零依赖**，不是零数据；换回的收益是坐下、踢、迈步、伸手等多样自然交互行为，而不是被僵硬步态模板卡死。
- 外部输入几乎只有第一视角视觉、本体感觉仅「少量」，因此该设定的适用边界与失败模式高度依赖观测质量，这一点本页未展开。
- 本页为 **策展清单索引** 摘要，量化 benchmark、消融与实机指标须以深读笔记与论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [策略优化](../methods/policy-optimization.md)：了解策略训练目标。
- [PPO](../methods/ppo.md)：用于理解策略更新的背景。

## 参考来源

- [humanoid_pnb_zerowbc.md](../../sources/papers/humanoid_pnb_zerowbc.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video.html>
- 论文：<https://arxiv.org/abs/2603.09170>
- [arXiv PDF](https://arxiv.org/pdf/2603.09170)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 方法（3.1 数据采集、3.2 Motion Tokenizer、3.3 VLM 微调、3.4 通用交互跟踪）、§4.1 数据集、附录 D 真机部署；其余实验与附录略读

## 推荐继续阅读

- [机器人论文阅读笔记：ZeroWBC](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video/ZeroWBC__Learning_Natural_Visuomotor_Humanoid_Control_from_Egocentric_Video.html)
