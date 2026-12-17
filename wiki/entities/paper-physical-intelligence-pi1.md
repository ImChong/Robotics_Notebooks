---
type: entity
status: complete
project_id: physical-intelligence-pi1
venue: "Physical Intelligence Technical Report (2026-12)"
project: https://www.pi.website/blog/pi1
updated: '2026-12-17'
tags: [paper, vla, manipulation, physical-intelligence]
summary: Physical Intelligence 的 π₁ 从多模态预训练就引入机器人动作，通过任务推理、运动推理和连续动作块异步协作；视频联合训练不要求部署时先生成视频。
original:
- ../../sources/papers/physical-intelligence-pi1.md
sources:
- ../../sources/papers/physical-intelligence-pi1.md
related:
- ../methods/pi07-policy.md
- ../methods/vla.md
- ../concepts/world-action-models.md
- ../tasks/manipulation.md
---

# π₁：面向长程推理与灵巧控制的动作原生预训练 | π₁: Action-native pre-training for long-horizon reasoning and dexterous control

## 一句话定义

π₁ 不是给已训练好的视觉语言模型再接一个机械臂控制头，而是从多模态预训练开始就用动作数据塑造模型。执行时让任务推理决定「下一步做什么」，运动推理描述「手、底盘和躯干怎么动」，动作头才生成具体的连续指令。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 从观察和语言输出动作的机器人策略 |
| ViT | Vision Transformer | 从头训练的视觉编码器 |
| VAE | Variational Autoencoder | 把未来视频编码成训练用的潜变量 |
| TD | Temporal Difference | 用于训练价值专家的时序差分目标 |

## 为什么重要

视觉问题能回答对，不等于夹爪能把东西放对。π₁ 把网页图文、第一视角人类视频和机器人数据一起用于训练，让理解物体、推理到子任务与生成动作共享表征，再用独立消融检验收益。

| 条目 | 内容 |
| --- | --- |
| 机构 | 物理智能（Physical Intelligence） |
| 版本 | 2026-12-16 官方发布，33 页技术报告 |
| 开放范围 | 报告与演示公开；未核实到 π₁ 代码、权重或训练数据 |

## 核心机制

1. **数据与模型**：用 Qwen3 8B 的纯语言模型初始化，不直接采用 Qwen3-VL。自训 ViT 同时吃图文、动作监督、定位与稠密预测任务。Transformer 混合架构由视觉语言主干、动作/视频生成专家、价值专家组成。
2. **动作与视频协同训练**：用流匹配训练连续动作块及未来视频潜变量，用非对称注意力让视频分支读动作、禁止反向读取未来视频。部署可以直接生成动作，无需等待未来图像。价值专家学习分布式 V/Q，训练用连续优势分位数，而非简单二元好坏标签。
3. **多级闭环**：当前多视角图像加过去五个以 1 Hz 取样的观测，构成滚动视觉窗口；任务计划与对象状态通过文本记忆保留。任务层用较慢节拍检查进度、纠错和选子目标，运动层更频繁地生成文字运动意图，动作层异步读取最近结果并执行。

```mermaid
flowchart LR
    data["图文、第一视角视频、机器人轨迹"] --> vlm["自训视觉编码器 + 语言主干"]
    vlm --> joint["动作块与未来视频联合训练"]
    vlm --> value["V/Q 价值专家"]
    value --> joint
    vlm --> plan["任务推理与文本记忆"]
    plan --> motion["运动推理：接下来怎么动"]
    motion --> act["生成连续动作块"]
    joint --> act
    act --> robot["执行：关节、夹爪或底盘"]
    robot --> obs["新观测与执行结果"]
    obs --> plan
    obs --> motion
```

图依据报告 Fig. 3–4、§3.1–3.5；未取得作者实现，**不把报告示意图当源码时序图**。

## 工程实践

报告给出异步示例：任务层约每 1–2 秒更新，运动层约每 250 ms 更新；低层动作生成并行进行。这些是推理层节拍，不是电机频率，也不是通用动作向量维度。部署复现应分别记录观察时间、计划更新时间、动作块下发及执行反馈，检查等待推理和执行旧动作两个不同问题。

## 实验与评测

| 条件 | 作者报告 | 如何解读 |
| --- | --- | --- |
| 广覆盖真实任务 | 8 个未见环境、300 多条指令；跨所有对比模型超 10,000 回合 / 600 小时 | 不是 π₁ 单模型独自跑了 10,000 回合 |
| 物理任务时域 | π₁ **6 分 53 秒**，π₀.₇ **39 秒**，π₀.₅ **8 秒** | 用专家在同机体完成任务的遥操时长作为难度标尺，在约 50% 任务进度处拟合；非「连续自主运行时长」或整任务 50% 成功率 |
| 吞吐量 | π₁ 30.6、π₀.₇ 9.9 次成功/小时 | 墙钟计时同时体现动作速度和通过任务的能力；不是每小时推理次数 |
| 未见本体迁移 | 仿真 8 种新本体；实机 Dexmate Vega-1P 与 FANUC CRX-30iA 在简单操作中平均任务进度均超过 90% | 真机每方法/平台/任务按报告用 10 次；任务进度非成功率，不能外推到长程灵巧任务 |
| 超长专用任务 | 做菜、洗衣归位、线束、制造备料等 | 含任务家族或任务级微调，与前述通用评测及零样本迁移是不同证据 |

## 与其他工作对比

- **对比 [π₀.₇](../methods/pi07-policy.md) 与 π₀.₅**：在以专家遥操时长衡量的物理任务时域上（约 50% 任务进度处拟合），π₁ 达到 6 分 53 秒，对比 π₀.₇ 的 39 秒与 π₀.₅ 的 8 秒；吞吐量上 π₁ 为 30.6 次成功/小时，对比 π₀.₇ 为 9.9 次成功/小时。
- **对比基于现成 VLM 的 VLA 改造路径**：π₁ 不直接采用 Qwen3-VL，而是以 Qwen3 8B 纯语言模型初始化并从头训练 ViT，在多模态预训练阶段即联合引入动作与未来视频潜变量监督。

## 局限与风险

训练数据覆盖广，短任务可能与训练提示语义类似；作者按时长分组后检查重叠，不能把所有短任务称作严格未见。未见机体的长程灵巧泛化、数小时记忆和复杂环境恢复仍待验证；公开演示不能替代部署验收。本页未运行模型。

## 结论

π₁ 的增量在于让动作参与多模态预训练，并把动作之前的推理拆成任务与运动两档。训练期预测视频提供额外监督，不能据此断言部署一定先「想象出一段画面」才动。

## 关联页面

- [π₀.₇](../methods/pi07-policy.md) · [VLA](../methods/vla.md)
- [世界动作模型](../concepts/world-action-models.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [Physical Intelligence 一手归档与全文核对](../../sources/papers/physical-intelligence-pi1.md)

## 推荐继续阅读

- [官方技术报告](https://www.pi.website/download/pi1.pdf) · [官方博客与演示](https://www.pi.website/blog/pi1)
