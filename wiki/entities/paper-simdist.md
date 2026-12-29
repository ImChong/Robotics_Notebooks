---
type: entity
project_id: simdist
arxiv: "2603.15759"
project: https://sim-dist.github.io/
code: https://github.com/CLeARoboticsLab/simdist
status: complete
updated: 2026-12-29
tags: [paper, robotics, ut-austin, uw, fieldai]
summary: "将仿真专家及混合质量轨迹蒸馏到规划型潜世界模型，在真实数据上冻结表征奖励价值与策略先验，仅微调潜动力学。"
original:
  - ../../sources/papers/simdist.md
sources:
  - ../../sources/papers/simdist.md
  - ../../sources/sites/simdist.md
  - ../../sources/repos/simdist.md
related:
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../methods/model-predictive-control.md
---

# SimDist：仿真蒸馏世界模型与快速真实适应 / Simulation Distillation: Pretraining World Models in Simulation for Rapid Real-World Adaptation

## 一句话定义

将仿真专家及混合质量轨迹蒸馏到规划型潜世界模型，在真实数据上冻结表征奖励价值与策略先验，仅微调潜动力学。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MPPI | Model Predictive Path Integral | 采样候选动作序列求规划 |
| BC | Behavior Cloning | 专家动作模仿 |
| POMDP | Partially Observable Markov Decision Process | 部分可观测控制问题 |

## 为什么重要

不准确的模拟器仍能提供有用的结构先验；将信息辨识、真实适配与闭环策略任务指标分离，可减少昂贵真机交互。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 德克萨斯大学奥斯汀分校（UT Austin）、华盛顿大学（University of Washington）、FieldAI |
| 作者 | Jacob Levy、Tyler Westenbroek、Kevin Huang、Fernando Palafox、Patrick Yin、Shayegan Omidshafiei、Dong-Ki Kim、Abhishek Gupta、David Fridovich-Keil |
| 原文 | [arXiv](https://arxiv.org/abs/2603.15759v2) |

## 核心原理与流程总览

带特权状态的仿真专家与训练中的次优 checkpoint 混合，向连续动作片段注入噪声；以仿真奖励、专家价值、动作和原始观测监督世界模型，只在未扰动专家动作上做 BC。编码器 E、历史 C、潜动力学 f、序列奖励 R 和价值 V、动作先验 π 在仿真预训练。动态 Transformer 一次预测 T 个未来 latent，MPPI 用累计奖励与终端价值评分。真机冻结 C/E/R/V/π，以真实下一观测固定编码的 latent 为 stop-gradient 目标，仅更新 f（SimDist+BC 另利用真实示范微调策略先验）。不要求像素重建，网站重建视频来自额外探针而非训练 loss。

```mermaid
flowchart TD
    A["专家与中间策略 checkpoint"] --> B["混合噪声轨迹和特权标签"]
    B --> C["潜模型和价值奖励策略先验预训练"]
    C --> D["MPPI 真机执行"]
    D --> E["真实观测动作轨迹"]
    E --> F["仅微调潜动力学"]
    F --> D
```

## 评测与对比

UR5e 3路224×224 RGB+关节状态，64维潜空间、H=T=5、5Hz，100k轨迹/任务，20次评估及45s成功门槛；在线每20回合微调。Go2 12D关节位置目标＋本体/局部高度图，H=T=25，RTX4090M 规划50Hz。作者附录C：4096 env×25000步约100M数据点（不是100M完整轨迹，正文措辞需区分）；专家PPO约490M步，数据生成约7h，预训练约28h / RTX4500 Ada。35.7分钟滑坡三速度合计14/15，预训练0/15；32.1分钟记忆泡沫15/15，预训练5/15；RLPD泡沫失稳未报。仿真消融表I 插孔/桌腿成功0.90/0.85，expert-only等量数据0.10/0.05；重建 loss 0.32/0.21但四足奖励稍增。吞吐约1.5–2倍，相对零样本基线。

## 结论

**关键是明确从仿真保留什么、真机需要额外修正什么。**

1. 预训练数据需要覆盖失败、恢复与专家外动作，否则规划器会利用模型误差。
2. 冻结表征和价值前先验证潜状态及真实任务价值排序。
3. 区分真实数据时长和专家预训练算力，分别验收闭环成功与模型预测损失。

## 工程实践

scripts/finetune_model.py Hydra 设 finetune=True 后 trainer.train；get_dataset、训练/测试分割，读取 heads 配置并通过 create_param_filter 与 nnx.DiffState 只求对应参数梯度；nnx.jit train_step 调 loss_fn、optimizer.update；config/finetune_model.yaml 指向 world_model_dynamics_only loss/head，MPPI Controller.run_control 调候选采样和 _calc_returns。公开 Go2 配套 ROS2 workspace。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as scripts/finetune_model.py
    participant T as modeling.trainer
    participant D as dataset
    participant M as World model
    participant O as nnx Optimizer
    S->>T: train finetune True
    T->>D: get_dataset and split
    T->>M: restore and select dynamics heads
    loop train_step
        D-->>T: model inputs and labels
        T->>M: loss and selected gradients
        M-->>O: dynamics gradients
        O->>M: optimizer.update
    end
```

以固定提交的[源码归档](../../sources/repos/simdist.md)为依据；运行路径为已发布子集，而非论文所有真机实验。

## 局限与风险

MIT仓库公开 Go2 训练、部署、微调入口、Go2 checkpoint 树；README 明示 manipulation code coming soon。未下载大权重或真实运行。冻结价值可能饱和或错误排序而限制上限；依赖特权仿真监督及覆盖广泛的候选动作。硬件速度不是人形验证。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [model-based-rl](../methods/model-based-rl.md)
- [model-predictive-control](../methods/model-predictive-control.md)
- [纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [论文归档](../../sources/papers/simdist.md)
- [项目页归档](../../sources/sites/simdist.md)
- [代码归档](../../sources/repos/simdist.md)

## 推荐继续阅读

- [完整原文与附录](https://arxiv.org/html/2603.15759v2)
