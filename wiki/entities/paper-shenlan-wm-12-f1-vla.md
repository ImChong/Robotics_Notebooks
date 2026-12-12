---

type: entity
tags: [paper, world-models, shenlan-survey, open-source, hit, shanghai-ai-lab]
status: complete
updated: 2026-12-12
arxiv: "2509.06951"
venue: —
summary: "MoE 三模块：感知、视觉预见、控制；下一尺度预测 + 预见引导 IDM。"
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-02-joint.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/shenlan_wm_survey_12_f1-vla.md
sources:
  - ../../sources/papers/shenlan_wm_survey_12_f1-vla.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
---

# F1-VLA

**F1-VLA** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 12/15** 篇，归类为 **02 联合架构**。

## 一句话定义

MoE 三模块：感知、视觉预见、控制；下一尺度预测 + 预见引导 IDM。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoE | Mixture-of-Experts | 门控网络加权组合多个专家子网络 |
| IDM | Inverse Dynamics Model | 由（未来）状态反推所需动作/力矩的模型 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |

## 为什么重要

- MoE 三模块：感知、视觉预见、控制；下一尺度预测 + 预见引导 IDM。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 02**。

## 流程总览

```mermaid
flowchart TD
    IN["指令 l + 当前观测 o_t（+ 历史观测 o_t-m…o_t-1）"] --> UND["理解专家：SigLIP 视觉特征 + 语言，decoder-only Transformer（PaliGemma 结构，源自 π0）"]
    UND --> GEN["生成专家：多尺度残差 VQ 编码历史帧 + 时序卷积聚合，next-scale 自回归生成 foresight token"]
    GEN --> IMG["解码得到目标条件的视觉预见 ô_t+1"]
    UND --> ACT["动作专家：flow matching 预测动作块（Gemma 骨干，源自 π0）"]
    IMG --> ACT
    Q["本体感觉 q_t"] --> ACT
    ACT --> OUT["动作块 â_t:t+k（预测式逆动力学）"]
    subgraph TRAIN["三阶段训练"]
        S1["Stage I：冻结理解专家，对齐生成专家（teacher forcing 的 token NLL）"] --> S2["Stage II：公开机器人数据上联合训练三专家"] --> S3["Post-train：任务数据微调以适配本体"]
    end
```

图依据：论文 §2.1–§2.4 / Fig. 2、Fig. 3 与式 (1)–(4)；专家间注意力（UGA progressive attention）为因果层级：生成专家看理解专家，动作专家看前两者，反向无信息流。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 12/15 |
| 路线 | 02 联合架构 |
| 出处 | — |
| 文内引用 | 24（2026-06-02，策展） |
| arXiv | [2509.06951](https://arxiv.org/abs/2509.06951) |

## 核心机制（归纳）

### 1）策展导读要点

未来观测与动作在同一扩散/自回归骨干中联合建模，减少级联误差累积；适合端到端 VLA/操控闭环。

### 2）策展导读要点

MoE 三模块：感知、视觉预见、控制；下一尺度预测 + 预见引导 IDM。

## 结论

**F1-VLA 在联合架构里再切一刀：用 MoE 把感知、视觉预见、控制拆成三个模块，让「预见」显式成为控制的前置条件，而不是隐含在同一份权重里。**

- 起作用的机制是 **下一尺度预测 + 预见引导 IDM**：先生成视觉预见，再由逆动力学模型反推动作，三模块经门控加权组合。
- 与同属 **路线 02 联合架构** 的项目共享「未来观测与动作同骨干、减少级联误差累积」的动机，但 F1-VLA 把模块边界显式拆开，代价是多一层 MoE 调度与训练复杂度。
- 本页为 **清单索引策展编译**；文内引用 24（2026-06-02 策展）低于同栈多数项目，但引用量与下游任务增益无简单线性关系，量化指标与 License / 权重均以原文和项目页为准。

## 工程实践

### 源码运行时序图

对应官方仓库 [`InternRobotics/F1-VLA@633ef63`](https://github.com/InternRobotics/F1-VLA/tree/633ef63)（主训练入口 `train_hf.py` 与核心模块 `f1_vla/src/models/modeling_f1.py`、`paligemma_with_expert.py`、`base_config.py`）。以下按已核对的 HuggingFace 训练入口展示运行流程（未实跑 GPU 训练）：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as 训练启动器
    participant Train as "train_hf.py"
    participant Cfg as "f1_vla/src/configs/data_config.py"
    participant Model as "f1_vla/src/models/modeling_f1.py"
    participant Expert as "paligemma_with_expert.py"

    CLI->>Train: 解析配置路径与训练超参
    Train->>Cfg: 构建多模态/机器人轨迹 Dataset
    Train->>Model: 初始化 F1-VLA 配置与双专家/记忆骨干网络
    loop 梯度更新步
        Train->>Model: 前向传入当前/历史图像与状态
        Model->>Expert: PaliGemma VLM 联合专家网络计算世界预测与动作头损失
        Expert-->>Train: 反传总损失并更新权重与检查点
    end
```

## 常见误区与局限

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

- **对比单体式 VLA 与纯像素预见基线**：F1-VLA 采用感知、视觉预见与控制三专家 MoE 分工，结合下一尺度预测与预见引导逆动力学模型（IDM），避免单体骨干在视觉生成与低层动作控制间的能力冲突；具体定量对比以原文 PDF 与同栈总览页为准。

## 关联页面与关系

- 路线 hub：[world-models-route-02-joint.md](../overview/world-models-route-02-joint.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_12_f1-vla.md](../../sources/papers/shenlan_wm_survey_12_f1-vla.md)

## 关联页面

- [视觉–语言–动作模型](../methods/vla.md)：了解视觉、语言与动作接口。
- [生成式世界模型](../methods/generative-world-models.md)：了解世界预测与动作生成。

## 参考来源

- [shenlan_wm_survey_12_f1-vla.md](../../sources/papers/shenlan_wm_survey_12_f1-vla.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2509.06951)：已通读方法部分（实验与附录以略读为准）：§2 The F1 Framework（2.1–2.4）

## 推荐继续阅读

- [arXiv:2509.06951](https://arxiv.org/abs/2509.06951) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
