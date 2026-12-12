---
type: entity
tags:
  - paper
  - humanoid
status: complete
updated: 2026-12-12
arxiv: "2610.36452"
project_id: stochastic-motion-tokenization-humanoid-wbc
related:
  - ../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/papers/stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md
sources:
  - ../../sources/papers/stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md
summary: "随机动作标记化全身控制：基于随机动作标记化的人形全身控制（arXiv:2610.36452）：用随机动作 Tokenizer 将全身运动压缩成离散 token，并将 token 直接输入跟踪策略；同一接口能够生成并执行行走、格斗、舞蹈以及长时技能转换。"
---

# 随机动作标记化全身控制：基于随机动作标记化的人形全身控制

**随机动作标记化全身控制**（*Whole-Body Humanoid Control via Stochastic Motion Tokenization*，[arXiv:2610.36452](https://arxiv.org/abs/2610.36452)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（人形/四足）。本页已对照论文全文复核，周报作为发现入口。

## 一句话定义

**随机动作标记化全身控制：基于随机动作标记化的人形全身控制——用随机动作 Tokenizer 将全身运动压缩成离散 token，并将 token 直接输入跟踪策略；同一接口能够生成并执行行走、格斗、舞蹈以及长时技能转换。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：速度指令不足以描述舞蹈、格斗等复杂全身动作，而密集动作参考不适合作为高层任务接口。

## 流程总览

```mermaid
flowchart TD
    D["LAFAN1 / BONES-SEED 动作数据<br/>已重定向到 G1 29 自由度，30 Hz，24 帧窗口（0.8 s）"] --> FK["特征 x：q(36) + 14 个身体站点位置与 rot6d（共 162 维）"]
    FK --> S1["Stage 1：DAPS 随机离散自编码器<br/>编码器 q_θ 输出 16 个 token（词表 1024，160 bit）"]
    S1 --> DEC["解码器 p_φ：预测 q，再经可微正运动学得到站点"]
    S1 -->|"冻结 q_θ，按温度 T 采样 token"| S2["Stage 2：TrajectoryGPT<br/>编码器-解码器 Transformer，12 层"]
    C["上下文 c：行为标签 ℓ（one-hot / 文本嵌入）+ 前 N=8 个 latent 块"] --> S2
    S2 -->|"预测下一 token 块，回灌为历史（可从 start token 起步）"| LB["滚动 latent 缓冲 L=3 块<br/>当前 0.8 s + 未来 1.6 s，可含 wildcard 块"]
    LB --> S3["Stage 3：单个 PPO 跟踪策略<br/>观测：本体感知 + 相位 + latent 缓冲"]
    S3 -->|"DeepMimic 式跟踪奖励 + 域随机化"| ROBOT["Unitree G1：50 Hz 部署"]
    DEC -.->|"token 解码为参考运动，用于奖励计算"| S3
```

图依据：论文 §III-A/B/C（Stage 1–3）、Fig. 1、§V（部署循环不含 TrajectoryGPT 与 DAPS 解码器）。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.36452](https://arxiv.org/abs/2610.36452) · [PDF](https://arxiv.org/pdf/2610.36452) |
| **作者（arXiv）** | Drolet, Michael, Arenz, Oleg, Peters, Jan |
| **机构（周报所述，未逐条核实）** | 达姆施塔特工业大学、德国人工智能研究中心、hessian.AI、Robotics Institute Germany |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02） |
| **周报所述创新点** | 用随机动作 Tokenizer 将全身运动压缩成离散 token，并将 token 直接输入跟踪策略；同一接口能够生成并执行行走、格斗、舞蹈以及长时技能转换。 |

### arXiv 摘要节选（英文原文）

> While velocity-commanded RL policies are effective for controlling quadrupeds, they are a limited interface for humanoids that need to perform complex whole-body motions. Furthermore, RL tracking policies for whole-body motions typically have limited information about the desired future motion, preventing them from performing controlled deviations to achieve long-term task success; such information is particularly relevant when a controller must prepare for transitions between behaviors.

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

- 周报与摘要给出的数字/场景已写入上表「创新点」与摘要节选；其余实验细节、基线与成功率定义请回到论文正文。
- 读法：先对齐任务设定、传感器与成功定义（仿真/真机），再解读 headline 数字，勿跨论文直接比较。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**随机动作标记化全身控制：基于随机动作标记化的人形全身控制。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

匹配码率后 DAPS 在 BONES-SEED/LAFAN1 的关节位置 MSE 分别 7.1±0.3、14.4±1.0（×10⁻³）。温度从 0 到 1 改变 74.8% token 位置，重建 RMSE 从 0.2476 到 0.2488，不是实机成功率。

## 工程实践

分清 0.8 秒参考块和低层跟踪反馈；高层预排的 token 不读低层实测机器人状态，故不是全系统实时重规划。验证新目标路径还需单独加全局条件。

## 关联页面

- [senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md](../../sources/papers/stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
- [arXiv:2610.36452](https://arxiv.org/abs/2610.36452)
- [arXiv PDF](https://arxiv.org/pdf/2610.36452)：已通读方法部分（实验与附录以略读为准）：§III 方法（DAPS / TrajectoryGPT / RL 跟踪）、§IV 实验、§V 讨论

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.36452)
