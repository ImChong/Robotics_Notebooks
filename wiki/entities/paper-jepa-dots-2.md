---
type: entity
tags: [paper, jepa, world-model, wam, vla, robot-learning, tsinghua, stanford]
status: complete
updated: 2026-12-24
arxiv: "2612.36972"
project_id: jepa-dots-2
original:
  - ../../sources/papers/jepa_dots2_arxiv_2612_36972.md
sources:
  - ../../sources/papers/jepa_dots2_arxiv_2612_36972.md
related:
  - ../methods/visual-representation-learning.md
  - ../methods/robot-policy-learning.md
  - ../concepts/world-action-models.md
  - ./paper-jepa-wam.md
  - ./paper-lejepa.md
summary: "JEPA Dots 2 将不读指令的物理历史和跨视图目标/物体查询分成两个条件支路，在共享预测/动作 MoT 中训练；推理只读取 7 个上下文 token 生成控制，不用预测未来候选来规划。"
---

# JEPA Dots 2：物理动态与任务意图分离的紧凑动作预测模型

## 一句话定义

用共享的视觉编码器学习指令无关的物理历史，再用语言驱动的物体与目标跨视图查询补足任务条件，让动作生成器在少量上下文 token 下生成可闭环执行的动作块。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 联合嵌入预测架构 |
| V-JEPA | Video Joint-Embedding Predictive Architecture | 视频视觉潜表征编码 |
| SIGReg | Sketched Isotropic Gaussian Regularization | 对视觉子空间施加高斯正则 |
| MoT | Mixture of Transformers | 共享预测/动作任务的 Transformer 组 |
| LoRA | Low-Rank Adaptation | Qwen 低秩训练 |
| FM | Flow Matching | 动作块条件流匹配 |
| MSE | Mean Squared Error | 预测特征误差 |

## 为什么重要

即便表征有足够秩且预测损失很低，它仍可能遗漏支撑、接触等会逆转动作优先级的状态变量。若同一任务下释放优于移动在一个状态成立，在另一状态反过来，输入必须区别两个状态；有区别不意味着策略一定利用了正确特征。论文将动作相关性与防坍塌分开检验。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Xianhao Pan、Hanchao Li、Yunxin Liu、Jiankai Sun、Luhui Hu |
| 机构 | Z Robotics、清华大学（Tsinghua University）、斯坦福大学（Stanford University） |
| 论文 | arXiv v1（2026-12-22），13 页 |
| 开放情况 | 截至 2026-12-24 未核实 Dots 2 专属项目页、代码、权重或数据下载 |

## 核心原理

LIBERO 使用两台相机的各两帧，加 15 维本体状态和任务文字。冻结 V-JEPA 2.1 ViT-L/16；128×128 输入放大为 384×384。第 17、23 块的特征结合后转换为 24×24×256 网格。当前两视图末层各 576 个 patch，经冻结 1024→896 投影后共 1152 token 供 Qwen2.5-0.5B 解读语言。Qwen 本体冻结，训练 Q/K/V/O rank-32 LoRA。

| 接口（LIBERO） | 形状及可见条件 |
|---|---|
| 物理历史 H | 4×192；每帧空间 softmax 得视觉坐标表征，再附本体状态嵌入，不读语言 |
| 任务 G | 3×192；物体、目标两个查询从当前两视图同一 softmax 取信息，另有语言平均 token；残差保留查询本身 |
| 训练期预测 | 由 H + 两个已示范控制 token，预测 t+2 时两路视觉向量；不读 G |
| 动作专家 | 读取 H + G + 带噪动作序列，8×7 动作输出；不可读 clean 示范控制或预测结果 |
| 部署 | 每决策生成 H/G 一次，8 个 Euler 流积分步骤共用 7 个条件 token；执行前 2 个命令后再观测 |

预测与控制共用四层、宽 192、四头的 MoT，通过逐层掩码保证上述数据边界。未来视觉目标在主模型不是 stop-gradient 冻结目标，预测误差同时更新目标投影；冻结 backbone 仍可能产生子空间坍塌。对 z 的 192 维分为 8 个 24 维子空间，按相机、时刻在 batch 内加 SIGReg。任务查询训练辅以区域监督（24 demonstrations，12 tasks，区域标签不需要部署时提供），流匹配学习实际示范动作。

## 流程总览

```mermaid
flowchart TD
 I["两视图、两时刻图像"] --> E["冻结 V-JEPA 2.1"]
 E --> AD["共享视觉适配器"]
 AD --> H["物理历史 H：4×192"]
 P["15 维本体状态"] --> H
 E --> Q["冻结投影器 + Qwen/LoRA"]
 L["任务文字指令"] --> Q
 Q --> G["跨视图物体与目标查询 + 语言摘要"]
 AD --> G
 G --> T["任务 G：3×192"]
 H --> C["共享 MoT 动作专家"]
 T --> C
 N["带噪动作块"] --> C
 C --> O["8×7 动作块"]
 O --> R["执行前 2 步、重新观测"]
 R --> I
 H --> F["训练期预测头：t+2 每相机潜向量"]
 D["示范控制 2 token"] --> F
 E --> V["训练期未来视觉目标"]
 F --> S["预测损失"]
 V --> S
 AD --> SR["视觉子空间正则"]
 G --> REG["训练期区域监督"]
```

依据论文 Fig.1、Table 1、§3.2–3.4。部署路径不消费 F 的未来预测，不是用预测结果逐个筛选候选动作。

## Content–Structure 扩展（独立实验）

§5 的独立预测器基于 V-JEPA Policy，并不是 Fig.1 的动作专家本身。Content 从既有观测形成外观值；Structure 定义跨视图读入四个槽位的权重，使用候选命令生成写权重、增益及残差变化。此变体用 32×7 控制序列预测未来网格，可感知指令，不能据此修改主模型的「预测器不读指令」结论。颜色和夹爪两种干预的交叉组合检验因子职责；目标特征固定并 stop-gradient。

## 源码运行时序图

**不适用**：论文中的复用 checkpoint 是 JEPA-WAM，未找到 Dots 2 的可运行官方训练/推理工程、权重或数据入口；上面的流程为原文结构而非源码时序。

## 实验与评测

LIBERO 40 个训练已见任务，50 初态×2 评测种子/任务，共 4000 次。Dots 2 单次训练 60 epoch（每任务 45 条训练、5 条验证），按动作验证损失选第 59 轮。

## Dots 与 Dots 2 的对比

以下为 Table 2 作者结果。

| 套件 | Dots (%) | Dots 2 (%) | 变化（百分点） |
|---|---:|---:|---:|
| Spatial | 90.4 | 96.0 | +5.6 |
| Object | 95.8 | 98.5 | +2.7 |
| Goal | 88.5 | 88.2 | -0.3 |
| LIBERO-10 | 64.8 | 86.3 | +21.5 |
| 总体 | 84.875 | 92.250 | +7.375 |

- 总计 3395→3690 次成功；295 次增量中 215 来自长程套件。但视觉底座、语言编码、查询和区域监督均有改动，非单因素消融。
- Table 3：下游 7.87M（4.61M 共享预测及控制），Qwen LoRA 4.33M，训练参数约 12.20M / 总 812.44M（1.50%）。冻结模块推理仍运行，未证实 7.87M 等于部署全模型或端到端速度。
- §4.3：匹配初态与噪声的 5 个场景×两种目标，各 500 step 上限，10/10 成功（不计入主表）。指定 plate 的初始目标区域质量 0.9984，指定 stove 时 0.000167；只有 plate 有区域监督。G 的查询残差及语言都可影响输出，不能把注意力图当作唯一解释。
- §4.4：双臂 TR2，两条指令分别训练策略，各约 500 条演示，三相机 5 Hz，8×20 双臂动作块。Fig.4 仅展示目标框位移后的路径调整与掉笔后的重抓，未公布总体真机成功率。5 Hz 是图像输入，不是已核实的动作发布率或关节内环率。
- §5：独立 Content–Structure 变体跨示范颜色迁移误差 0.93861 vs 0.94829，改善 0.00967（95%区间 [0.00703,0.01204]，对十个任务在固定权重下重采样）。相反，预测夹爪两命令差异的误差为 0.83698 vs 0.83128；两种架构两次闭环成绩均为 30/30 和 28/30。颜色迁移略好不意味着反事实动力学或策略成功率变好。

## 结论

**Dots 2 提供了控制条件压缩与动作相关性诊断的实例，但没有解决所有 JEPA 物理推理问题。**

1. 测防坍塌与测决策相关信息要分开。
2. 复用 7 个任务/历史 token 能减少动作专家的上下文规模，不消除上游编码成本。
3. 通过固定场景、噪声和历史，仅改指令，可检查第一段动作是否响应任务条件。
4. 不能由热图、表征预测误差或成功演示直接证明物理反事实推理能力。
5. 下一步应留出物体×目标组合，独立改变外观和几何支撑，测两种可行动作的偏好逆转及预测校准。

## 工程实践

如果复现主模型，先明确摄像头顺序、两帧历史、本体字段及控制归一化，再对照 Table 1 注意力掩码，确保控制专家没有读取训练期真实控制或未来帧。部署端计时分开记录视觉/Qwen、动作流积分、观测更新和控制发送。该建议不是已执行代码或频率测量。

## 局限与风险

目前 LIBERO 是已见任务的新初态；TR2 的两个策略独立训练，不可当成同一通用多任务 checkpoint。预测 uncertainty 的校准仍是公开研究问题。没有专属源码、完整评测轨迹或权重，未独立验证论文实测数据。

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)：对照视觉潜空间与可用于行动的特征。
- [机器人策略学习](../methods/robot-policy-learning.md)：流匹配动作生成与闭环执行。
- [世界动作模型](../concepts/world-action-models.md)：训练时预测未来、部署仅动作的类型。
- [JEPA-WAM](./paper-jepa-wam.md)：借用投影器及语言权重的先行工作。
- [LeJEPA](./paper-lejepa.md)：防坍塌原理，不能直接推导控制能力。

## 推荐继续阅读

- [WAM 纵深路线](../../roadmap/depth-wam.md)
- [JEPA Dots 第一代原文](https://arxiv.org/abs/2611.24062)
- [Dots 2 原文](https://arxiv.org/html/2612.36972v1)

## 参考来源

- [原文归档](../../sources/papers/jepa_dots2_arxiv_2612_36972.md)
