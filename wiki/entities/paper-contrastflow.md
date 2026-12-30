---
type: entity
project_id: contrastflow
arxiv: "2612.27445"
project: https://contrastflow.github.io/
code: https://github.com/dwipddalal/ContrastFlow
tags: [paper, vla, wam, flow-matching, test-time-guidance, visual-grounding, manipulation]
status: complete
updated: 2026-12-30
summary: "ContrastFlow 在冻结流匹配策略中掩蔽高注意力视觉证据，放大原预测与反事实预测的速度差；不重新训练即可改善视觉条件化，但需额外前向与正确的注意力定位。"
original: ../../sources/papers/contrastflow_arxiv_2612_27445.md
sources:
  - ../../sources/papers/contrastflow_arxiv_2612_27445.md
related:
  - ../methods/action-chunking.md
  - ../methods/diffusion-policy.md
  - ./paper-pi05-open-world-vla.md
---

# ContrastFlow：测试时视觉证据对比引导

原文：[arXiv v2 PDF](https://arxiv.org/pdf/2612.27445v2) · [项目页](https://contrastflow.github.io/) · [代码](https://github.com/dwipddalal/ContrastFlow)

## 一句话定义

让冻结的流匹配机器人策略分别看到完整场景与隐藏当前高注意力视觉证据的场景，然后把两者预测速度之差加回完整场景的速度，削弱对训练轨迹位置的过度依赖。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| WAM | World Action Model | 联合预测世界与动作 |
| CFG | Classifier-Free Guidance | 无分类器引导 |
| OOD | Out-of-Distribution | 分布外 |
| KV | Key-Value | 注意力缓存 |
| MSE | Mean Squared Error | 均方误差 |

## 为什么重要

视觉注意力找到新位置，并不必然使控制策略执行新位置的动作。物体换位后原策略仍可能重放示范动作，精细装配时这一偏差足以让任务失败。该方法修正的是从已编码视觉到动作的条件强度，而不是另训目标检测器或重新学习技能。

## 核心机制

1. 对输入图像、语言指令及机器人状态生成原条件；平均指令 token 到视觉 token 的多头注意力，去除经常固定出现的 attention sinks 与空间孤立尖峰，按相机选择高分 token。
2. 保持指令和状态不变，将选中证据的嵌入置零，计算负条件。相同噪声动作块和流时间下得到原速度 v 和负速度 vn，使用 v_guided = v + ω(v − vn)，再进行 Euler 积分。这里速度是流空间去噪方向，并非机器人关节速度命令。
3. π0.5 实现每次重规划用 PaliGemma 第 12 层（18 层）、16×16 相机 token 网格；固定 sink 在至少半数帧层组合高于八邻域均值 3 倍，过滤 8–13 个位置；剩余尖峰替换和 Gaussian/5×5 平滑后选择 15%。保留位置及 padding mask，重算两个 KV；10 步中第 1 步不引导。
4. Cosmos3 Reasoner 取第24/36层，用通用描述作参照，图像掩码映射到当前帧 VAE latent。RoboLab 用 4 步 UniPC、每步掩蔽当前状态，额外于语言 CFG；LIBERO-PRO 用30步、独立负分支轨迹，抓取前腕视角、持物后外部视角；源码还包含动作修正平滑和保留夹爪通道，不能简化为两架构完全相同。

```mermaid
flowchart LR
  O["图像 / 指令 / 状态"] --> P["冻结原策略 Prefix"]
  P --> A["语言到视觉注意力"]
  A --> M["去 sink / 选择视觉证据"]
  M --> N["重算掩蔽 Prefix KV"]
  P --> V["原速度"]
  N --> W["负参考速度"]
  V --> G["v + ω × 差值"]
  W --> G
  G --> E["积分 / 解码动作块"]
  E --> C["执行部分动作并观测"]
  C --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant C as Policy caller
  participant P as ContrastFlow.sample
  participant E as encode_prefix
  participant F as guided_flow
  C->>P: observation / noise
  P->>E: full prefix and attention
  E-->>P: KV and layout
  P->>P: select_evidence and clean_map
  P->>E: zero_keep mask
  E-->>P: negative KV
  P->>F: state, two KV, noise
  loop 10 Euler steps
    F->>F: positive velocity
    opt after first step
      F->>F: negative velocity and contrast
    end
    F->>F: integrate
  end
  F-->>P: normalized actions
  P-->>C: action chunk
```

## 评测与对比

论文作者报告，RoboLab-120 为120任务×10回合；LIBERO-PRO swap 为4组×10任务×50初始状态。百分比差为百分点。

| 基础策略 | RoboLab 原始→引导 | LIBERO-PRO 原始→引导 |
|---|---:|---:|
| π0.5 | 27.1→33.7 | 26.9→33.1 |
| Cosmos3 | 36.8→40.8 | 19.1→23.9 |

π0.5 在 LIBERO-PRO 随机掩码27.4%、最低注意力25.0%、不滤 sink 31.1%、上次重规划掩码32.8%、当前掩码33.1%。对固定观测同噪声采样，末端位置协方差迹比0.51、平方偏差比0.915（几何均值）；均匀收缩动作方差反而使成功率27.1→24.3%，不等于越确定越好。失败样本子集中66.2%两阶段均关注正确区域；不能推广为所有失败的比例。方差降低依赖同噪声两速度方向的相关性（中位余弦0.94、掩蔽噪声响应更强约12%），并非普适保证。

真机 UFactory xArm7，GELLO 任务各自示范50/51/100/70条，原策略先微调后冻结；下表是同一 π0.5 任务检查点的推理对比：

| 任务 | 回合/方法 | 原始 | 引导 |
|---|---:|---:|---:|
| 线缆插入 | 80 | 25.0% | 75.0% |
| 适配器迁移 | 40 | 20.0% | 62.5% |
| 离心管装载 | 40 | 25.0% | 60.0% |
| 滴定阀操作 | 60 | 11.7% | 50.0% |

滴定成功定义为抓稳并打开液阀、排液不断抓；附录 S3 加液位误差≤1 mL 的全60次试验成功率6.7→38.3%，不能把50%说成精确滴定成功率。Qwen-GR00T、Cosmos3-Edge、Anchor-Align、MolmoAct2另做前两任务，增益约20–43.3个百分点（每模型每任务35与30回合）。真机版本使用上一轮掩码、多分支 batch 和 Triton 注意力提取以减小成本。

## 工程实践

- 论文 π0.5 的 ω=1（RoboLab）、2（LIBERO-PRO），ρ=15%；Cosmos3 ω=1/3、ρ=30%/5%；真机 ω=1、ρ=10%。π0.5 官方公开代码 RoboLab 还对子分支负速度做最小二乘幅值投影，且显式 eager attention、两次 prefix 与9次额外 denoise 调用，不是论文真机低延迟 kernel 的完整发布。
- LIBERO 输入原图转180°、等比补边到224，末端位置、四元数转轴角和夹爪拼8维状态，输出通过原检查点变换回物理单位。RoboLab分析使用15步×8维实际动作（32通道标准化内部空间），LIBERO 执行5步子块。
- 评估应固定权重、初始状态、随机噪声、掩码 age、控制频率、设备；分别测 p50/p99 端到端闭环、执行成功和恢复，不能只看生成中位耗时。与 OneFlow 的目的是不同的：前者强化视觉条件，后者主要摊销串行去噪。
- 公开仓库 26 个 Python 文件 AST 解析、原始 RoboLab protocol 两个 CPU unittest 通过（1200 回合批次布局、失败批次恢复和去重）；缺 PyTorch，不运行 mask kernel、模型和真机。

## 局限与风险

依赖原模型已有正确视觉注意力和有意义的负参考；误关注、遮挡、快速场景变化或上一帧掩码过时可能把错误放大，过高 ω 或过大掩码可能损害动作。仅对22个非近零成功率任务扫描 ω=0.5–6、ρ=5–35%，不能保证所有模型任务有效。仓库 MIT、检查点与上游许可独立，Cosmos3 LIBERO 检查点需申请；真实任务所用示范、任务微调权重、完整真机部署与 Triton 实现未在固定仓库确认。论文结果未经独立闭环复现。

## 论文结论

用策略本身的注意力构造反事实视觉条件，可以在不改权重下减少动作对预训练行为先验的依赖；视觉对齐、低方差和真实任务成功并不是同一指标。

## 关联页面

- [动作分块与执行](../methods/action-chunking.md)
- [扩散策略](../methods/diffusion-policy.md)
- [π0.5](./paper-pi05-open-world-vla.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [论文与固定实现索引](../../sources/papers/contrastflow_arxiv_2612_27445.md)

## 推荐继续阅读

- [作者原文](https://arxiv.org/pdf/2612.27445v2#page=12)：附录 A–F 的引导条件、数据、偏差方差分析及实验设置。
