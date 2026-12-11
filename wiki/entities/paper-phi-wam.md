---
type: entity
project_id: phi-wam
tags: [paper, world-action-model, manipulation, latent-action, ouc, ustc]
status: complete
updated: 2026-12-10
arxiv: "2612.06836"
project: "https://phi-wam.netlify.app/"
summary: "预测下一动作块末端的控制相关潜特征，用教师与学生预测的一致性监督残差门控，保留当前观测作为动作生成的主路径。"
original: ../../sources/papers/phi-wam_arxiv_2612_06836.md
sources:
  - ../../sources/papers/phi-wam_arxiv_2612_06836.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
  - ../methods/diffusion-policy.md
---

# Φ-WAM：用控制相关转移条件化潜在世界动作模型｜A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation

## 一句话定义

先把当前画面和指令转成描述控制相关变化的离散规格，由潜在世界模型预测动作块末端特征；动作策略以当前观测为主，用门控吸收预测证据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 用世界预测服务于机器人动作生成 |
| VLM | Vision–Language Model | 从当前图像和指令预测转移码 |
| IDM | Inverse Dynamics Model | 训练时从成对观测提取转移 |
| FDM | Forward Dynamics Model | 从当前特征和转移码预测未来特征 |
| VQ-VAE | Vector Quantized Variational Autoencoder | 用离散码本约束转移规格 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 中国海洋大学、中国科学技术大学、five-ages |
| 版本 | arXiv:2612.06836v1，2026-12-04 |

在[操作任务](../tasks/manipulation.md)中，生成的未来可能反映照明或相机变化，而非夹爪和物体。模型也可能在遮挡时猜错。本文把预测的内容与采用预测的力度分开；对照[扩散策略](../methods/diffusion-policy.md)时，不能把动作块接口误作动作扩散，本文解码器按连续动作的 L1 误差训练。

## 核心原理

1. **学转移码（§3.2）：** 冻结 DINO 编出成对特征。第一阶段让受限容量辅助码本承接任务文本未表达的图像变化；第二阶段冻结辅助码本与查询分支，用新码本学习控制相关残差。这是学习目标，不是去除任意背景影响的证明。
2. **预测未来（§3.3）：** 推理时 VLM 预测 4 个离散转移 token，共享码本含 16 个 128 维条目。冻结 FDM 用当前空间特征和预测码建模动作块末端（H=12，目标偏移 H−1）；控制无关码置零，不重建 RGB。
3. **按一致性融合（§3.4）：** 当前观测与未来特征分别池化，向量门控只调制预测残差，再与 VLM 转移隐藏状态解码动作。训练时教师码和学生码分别输入同一个冻结世界模型，未来表征越一致，监督的门值越大；推理不调用教师。

```mermaid
flowchart LR
  A["当前画面与指令"] --> B["VLM 预测离散转移规格"]
  A --> C["当前观测证据"]
  A --> D["当前 DINO 空间特征"]
  B --> E["冻结 FDM 预测动作块末端特征"]
  D --> E
  E --> F["投影并调制预测残差"]
  C --> F
  C --> G["保留当前证据的融合"]
  F --> G
  G --> H["动作解码器输出连续动作块"]
  B --> H
  I["训练期成对观测生成教师码"] -. "教师与学生预测一致性" .-> F
```

## 工程实践

对照不开预测、保留预测不开门、只用动作损失训练门、加入一致性监督四种设定；固定相机、动作时域和试次，分开测扰动、接触失效与端到端时延。项目展示真机视频及热图；未见可运行代码，不画源码时序，未复跑策略。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

| 设定 | 作者报告 | 条件 |
|---|---|---|
| LIBERO | 四套平均 98.5%，X-VLA 98.1%；Long 单项 97.0% | 每套 10 个任务，每任务 50 回合；作者方法 3 种种子 |
| LIBERO-Plus Long | 55.0%，OpenVLA-OFT 无腕相机版本 52.2%；Camera 5.3% | 仅第三人称输入，2,519 个扰动实例各一次，按实例微平均 |
| 真机三项 | 25/30、23/30、20/30，共 68/90（75.6%）；VLA-JEPA 55.6% | 各方法每任务以 50 条遥操作示范微调，不是零样本 |

相同扰动消融中，仅反应式 VLA 为 39.9%；控制相关预测无门控 50.1%，有动态门但无一致性损失 52.3%，完整 55.0%。512 个留出转移中门活性与预测误差呈负相关（Spearman −0.979），不是故障概率校准或在线安全验证。

## 结论

潜特征预见的价值在于补充当前观测，而不是取代当前观测。验收时分别检验预测内容、融合增益和执行时延；仿真 55.0% 不与真机 75.6% 混作同一协议。

## 局限

时域固定在动作块末端，不会自动按接触阶段缩短或关闭世界模型的调用。强相机扰动仍易失败。教师预测同样来自学习模型，门值的一致性证据不构成真机安全证明。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md)
- [操作任务](../tasks/manipulation.md)
- [扩散策略](../methods/diffusion-policy.md)
- [WAM 纵深](../../roadmap/depth-wam.md)

## 参考来源

- [原文档案](../../sources/papers/phi-wam_arxiv_2612_06836.md)

## 推荐继续阅读

- [作者项目主页与分任务演示](https://phi-wam.netlify.app/)
