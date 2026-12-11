---
type: entity
project_id: somawam
tags: [paper, pku, humanoid, loco-manipulation, world-action-models]
status: complete
updated: 2026-12-06
arxiv: "2612.04358"
project: https://wang-yinxi.github.io/SomaWAM/
summary: "SomaWAM 用带关节力矩幅值的双视角骨架监督全身预测，并以结构化身体—环境关系引导人形机器人动作生成。"
original:
  - ../../sources/papers/somawam_2612_04358.md
sources:
  - ../../sources/papers/somawam_2612_04358.md
  - ../../sources/sites/somawam.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/generative-world-models.md
  - ./paper-loco-manip-161-075-simple.md
  - ./paper-zeta0.md
---

# SomaWAM：学习身体如何与环境交互

**英文：** SomaWAM: Learning How the Body Meets the World

## 一句话定义

用带力矩颜色的骨架图监督模型学习身体如何运动、哪里在发力，再让结构化关系预测告诉动作专家「哪个身体部位在与什么交互」，生成 Unitree G1 的移动操作动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 结合未来观测预测与动作生成 |
| MoT | Mixture of Transformers | 为世界、关系、动作使用独立参数的专家 |
| DiT | Diffusion Transformer | 动作专家使用的去噪架构 |
| VAE | Variational Autoencoder | RGB 和骨架图共享的视频编码器 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学（Peking University） |
| 作者 | Yinxi Wang、Yiming Zhang、Jiaming Liu、Hao Chen 等 |
| 论文 | arXiv:2612.04358v1，2026-12-02 |
| 验证 | SIMPLE 仿真及 G1 + Dex3-1 真机 |

## 为什么重要

头部相机看不全腿部支撑，也不会直接显示手臂是否在承重。把姿态、执行器负载线索与手–物、脚–地关系分别建模，可以检验模型究竟是否利用了移动与操作共同需要的身体信息，而不是只看未来画面是否逼真。

## 核心原理

1. **世界专家：** Wan2.2-TI2V-5B 用未来头部 RGB 和两路虚拟骨架图训练。21 个关键点由正运动学给出，投影到头部向下与骨盆后方视角。骨段颜色取关联关节中最大的归一化力矩幅值；达到额定上限的 35% 即饱和，灰色表示无读数。颜色不表达力矩方向，也不直接测量接触力。
2. **关系专家：** Qwen3-VL-4B 从图像、指令及世界特征预测 60 个值槽：2 个姿态、52 个接触槽及 6 个场景关系槽。槽描述当前与下一次状态变化，例如手从空闲到抓箱。标注来自离线示范，不是运行时大模型下发控制代码。
3. **动作专家：** 0.58B DiT 将机器人状态与两路专家的特征结合，由流匹配生成动作块。训练中另有仅 RGB 的世界特征提取，训练期骨架预测分支提供监督；部署时用 RGB 和机器人状态，不生成骨架图，也不要求两台外加骨架相机。关系预测后再编码供动作专家使用，执行器目标由低层控制器跟踪。

## 流程总览

```mermaid
flowchart LR
  Demo["训练示范：状态、RGB、可用的力矩"] --> Bones["正运动学与双视角力矩骨架图"]
  Bones --> Aux["训练期联合预测未来 RGB 和骨架"]
  Aux -.监督同一世界专家.-> World["RGB 世界特征"]
  Obs["头部 RGB、稀疏历史、指令"] --> World
  Obs --> Code["预测并编码 60 个关系槽"]
  World --> Code
  World --> Act["动作专家：流匹配生成 16 步"]
  Code --> Act
  State["当前机器人状态"] --> Act
  Act --> WBC["低层全身控制器与双手目标"]
  WBC --> Obs
```

## 工程实践

真机采用 SONIC v1.1；16 步动作块以 50 Hz 执行，每 8 个控制步发起异步推理。Appendix A.4 的单 RTX 4090、每配置 400 次请求，优化后模型中位延迟 113.7 ms（P95 116.7 ms）；倒数 8.8 Hz 是中位模型延迟的倒数，不是 50 Hz 控制频率或端到端传感器延迟。评估部署时，应分别记录模型耗时、动作块更新和低层跟踪，并单列物体落点与末端释放阶段。

源码运行时序图：**不适用**（未核实 SomaWAM 可运行源码或检查点）。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.04358 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 评测

| 设置 | SomaWAM | 对照及口径 |
|---|---:|---|
| SIMPLE，六任务 × 三种随机化 | 96.7% 成功率 | Ψ₀ 75.2%，Astra + 示范 84.6%；按任务用 100 条示范微调、每任务每层评估 100 回合，部分对照引用已有报告 |
| G1 六项分布内任务 | 76.3% 平均进度 | Fast-WAM 55.0%；每任务每方法 60 回合，五个子阶段各计 20 分，不是完整任务成功率 |
| Carry Box 三类泛化变化 | 77.1% 平均进度 | Fast-WAM 56.7%；单独改变背景、颜色或形状，不重新微调 |

SIMPLE 的主体消融由仅 RGB 世界预测 86.6%，增至灰色骨架 91.4%、含力矩颜色 96.7%。这组逐步对照支持所测设置下的增益，不能把 5.3 个百分点外推到其他任务、控制器或硬件。

## 与其他工作对比

[ζ0](./paper-zeta0.md) 同样将场景和身体前瞻用于全身控制，但这里的额外表示是带力矩颜色的双视角 2D 骨架与显式接触关系；区分各自监督、动作接口和评测，不按两篇文章的汇总百分数直接排名。[SIMPLE](./paper-loco-manip-161-075-simple.md) 是评测基准，不是 SomaWAM 的发布仓库。

## 结论

**最值得复用的是把全身运动、发力线索与接触语义拆开监督，而不是增加部署相机。**

1. 缺力矩读数要与零力矩区分；颜色是幅值代理而非外力测量。
2. 关系槽有利于表达状态切换，却不等同于几何约束或执行程序。
3. 比较方法时分开记录二元仿真成功率、真机分阶段进度与推理/控制频率。

## 局限与风险

关系槽不显式约束物体与支撑面的几何。论文展示搬箱后放在桌缘导致翻落、收衣后在篮沿上方释放而落空。实验为任务级微调；真机不同形态、开放环境及安全性均不能由当前结果证明。官方项目页标注 Code Soon，未找到公开的配套训练/推理代码、检查点或新采集示范。本次为论文与项目页核对，未运行模型。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [SIMPLE 基准](./paper-loco-manip-161-075-simple.md)
- [ζ0](./paper-zeta0.md)

## 参考来源

- [论文 v1 通读与附录核对](../../sources/papers/somawam_2612_04358.md)
- [官方项目页与开放状态](../../sources/sites/somawam.md)

## 推荐继续阅读

- [SomaWAM 全文](https://arxiv.org/html/2612.04358v1)：重点对照 §3.3–3.5、Appendix A.3–A.4 与 F.2–F.5。
