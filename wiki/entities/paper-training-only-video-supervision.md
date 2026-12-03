---
type: entity
project_id: training-only-video-supervision
arxiv: "2610.34593"
project: https://training-only-video-supervision.pages.dev/
code: https://github.com/QINGkaka/training-only-video-supervision
tags: [paper, vla, world-model, robot-learning, manipulation, flow-matching]
status: complete
updated: 2026-12-03
summary: "用演示的未来视频对预训练 π₀.₅ 做辅助监督；两个损失更新共享表征，部署去掉整个视频分支。"
related:
  - ./paper-pi05-open-world-vla.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/training-only-video-supervision.md
sources:
  - ../../sources/papers/training-only-video-supervision.md
  - ../../sources/sites/training-only-video-supervision.md
  - ../../sources/repos/training-only-video-supervision.md
---

# 仅在训练时用未来视频监督预训练 VLA｜Future Prediction as Training-Only Video Supervision for Pretrained VLA Policies

## 一句话定义

TOVS 在预训练的 [π₀.₅](paper-pi05-open-world-vla.md) 上挂一个视频预测专家，用示范的未来画面改善共享表征；部署时删去视频专家及适配器，动作仍走原来的策略路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TOVS | Training-Only Video Supervision | 未来视频仅作为训练目标 |
| VLA | Vision-Language-Action | 从当前观测和指令生成动作的策略 |
| VLM | Vision-Language Model | 被两类损失共同训练的共享骨干 |
| DiT | Diffusion Transformer | 论文尝试的辅助视频专家之一 |
| VAE | Variational Autoencoder | 冻结的潜变量编码器 |
| RTC | Real-Time Chunking | 用于在线续接动作段的机制 |

## 为什么重要

未来帧包含物体运动、遮挡变化和任务进度，这是动作标签没有直接约束的信息。把它作为辅助监督，可保留 [VLA](../methods/vla.md) 的上线接口，同时检验是否必须在动作推理时生成视频。这是训练目标与部署路径的区分，不是一个可在部署时显式滚动未来的联合 WAM。

## 核心原理

- **因果条件。** 当前相机画面、语言和本体状态构成共享前缀。适配器映射共享特征，与冻结 T5 的文本特征拼接供视频交叉注意力读取；独立 VACE 条件路径给予当前画面。未来帧是训练目标，不是动作专家的观测。
- **掩码与梯度。** 冻结 Wan2.1 VAE 提供视频 latent；真机配置采样偏移 0、4、…、32，得到当前一块和未来两块，只对仍在同一回合的未来块计算流匹配损失。视频损失与动作损失共同更新视觉编码器和共享 VLM，私有动作专家只直接接收动作损失；共享前缀不会读取加噪动作后缀。
- **训练与部署。** 主要配置用随机初始化的 DiT-2.2B，但策略底座、辅助 VAE 和 T5 并不是从零训练。补充表 S1 的可训练规模约 5.516B，部署保留约 3.353B 策略；无额外视频推理不等于没有额外训练、存储或显存成本。

### 流程总览

```mermaid
flowchart LR
  obs["当前观测、语言和状态"] --> vlm["共享视觉语言前缀"]
  vlm --> act["π₀.₅ 动作专家"]
  act --> lossA["训练：动作损失"]
  vlm --> adapter["训练：前缀适配器"]
  adapter --> video["训练：视频专家"]
  cond["冻结 T5 特征、当前帧条件"] --> video
  demo["示范视频"] --> vae["冻结 VAE 与有效块掩码"]
  vae --> lossV["训练：未来 latent 流匹配损失"]
  video --> lossV
  lossV -.-> vlm
  lossA -.-> vlm
  act --> action["部署：原动作路径输出动作段"]
```

## 实验与评测

| 设置 | π₀.₅ 对照 → TOVS（随机 DiT-2.2B） | 比较边界 |
|---|---|---|
| RoboTwin 2.0 | 58.33% → 71.18%；TOVS Clean 84.84%、Random 57.52% | 每个 TOVS 配置在 50 项训练任务上各评 100 回合/条件，共 10,000 回合；两条件等权，对照是已发表参考而非此次同设置重训。 |
| 标准 LIBERO / LIBERO Plus | 96.85% → 98.05% / 84.66% → 85.15% | 标准 LIBERO 对照为公开参考；Plus 对照为作者评测，按 10,030 个场景汇总。 |
| AgileX ALOHA 双臂 | 34/80 → 49/80，即 42.50% → 61.25% | 四项任务，每项 100 条演示、每策略评 20 次，同训练预算、指令与测试条件。30 秒内无人工干预完成才算成功；挂杯仅 2/20 → 3/20。 |

### 视频专家对比与 WAM 消融

轻量随机 Transformer 的 Clean 达 85.22%，略高于随机 DiT-2.2B；预训练 DiT-5B 在五种专家变体中 Plus 最高（85.97%）。补充 §5 的 FastWAM/OpenWAM 实验另有训练与评测协议，标准或 Clean 条件有收益，所报告 Random 消融却均下降。

## 结论

未来视频监督可以改善所测 π₀.₅ 的动作执行，且不需要在推理路线上保留视频生成；不能从这组实验推出普遍的鲁棒性增益。

- 从同一预训练策略出发做动作损失与联合损失的匹配对照。
- 把 Clean、随机环境和未见任务分开报告，避免用均值掩盖退化。
- 先从轻量视频专家做训练成本对照，再视环境扰动下的收益扩大容量。
- 真机记录逐任务成功数及失败阶段；不能把叠碗的提升外推到仍难完成的挂杯任务。

## 工程实践

复现设计宜逐批检查视频窗口的回合边界、有效块分母和梯度路径，再用同一导出与动作采样设置测两类策略。RoboTwin 设置是预测 32 步、执行 24 步后重规划，动作去噪 10 步；这些是论文设置，不等于公开部署脚本。额外实测可同时记录有效块覆盖率、训练吞吐及动作推理延迟，分别确认数据开销和部署路径。

## 源码运行时序图

不适用：截至 2026-12-03，[官方仓库](../../sources/repos/training-only-video-supervision.md)只发布概览与图示；未核验到可运行实现、策略检查点或训练数据。上方流程图据论文描述，不是源码调用图；未复跑评测。

## 局限

主要证据限于 π₀.₅ 和所测训练预算、种子；更宽的种子统计及跨底座效果未验证。真机任务数和回合数有限，定性配对演示不能替代全样本统计。论文作者未把训练成本与部署延迟的区别当作新的真机性能测量。

## 参考来源

- [arXiv v4 正文与补充材料](../../sources/papers/training-only-video-supervision.md)
- [项目主页与真机演示入口](../../sources/sites/training-only-video-supervision.md)
- [配套仓库发布状态](../../sources/repos/training-only-video-supervision.md)

## 关联页面

- [VLA 策略](../methods/vla.md) 与 [操作任务](../tasks/manipulation.md)：当前观测到动作与双臂执行。
- [WAM 概念](../concepts/world-action-models.md) 与 [WAM 纵深 Stage 0](../../roadmap/depth-wam.md)：区分训练时的预测监督与部署时的联合预测。
- [OpenWAM](paper-openwam.md)：相关联合架构；注意 TOVS 补充实验协议不同。

## 推荐继续阅读

- 先读正文 §3 和补充表 S2 看清梯度与部署边界，再读表 S9、S11、S13 对照真机任务差异、WAM 消融和分布变化。
