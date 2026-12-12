---
type: entity
tags: [paper, vla, diffusion, manipulation]
status: complete
updated: 2026-12-12
arxiv: "2412.03293"
related:
  - ./paper-cogact.md
  - ./paper-diffusion-policy.md
  - ./paper-pi0.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-209.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-209.md
  - ../../sources/blogs/wechat_lumina_vla_survey_part1_2026-09-20.md
summary: "Diffusion-VLA（arXiv:2412.03293）：扩散解码的 VLA。"
---

# Diffusion-VLA

**Diffusion-VLA**（[arXiv:2412.03293](https://arxiv.org/abs/2412.03293)）收录于 Lumina [Embodied-AI-Guide 微信专辑](../../wiki/overview/embodied-ai-guide-wechat-album-curator.md)。本页为独立详情节点；实验数字以原文为准。

## 一句话定义

**在 VLA 内用扩散解码动作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| LLM | Large Language Model | 大语言模型 |
| IL | Imitation Learning | 模仿学习 |
| BC | Behavior Cloning | 行为克隆 |

## 为什么重要

分别复核分类物体、本体和视觉扰动下的同口径指标。

## 流程总览

```mermaid
flowchart LR
    IN["多视角图像 + 语言指令"] --> SIG["SigLIP 视觉编码<br/>(各视角共享骨干)"]
    SIG --> TR["Transformer<br/>压缩为 N 个 visual embeddings<br/>(多视角 token 拼接)"]
    TR --> VLM["Qwen2VL 作 VLM 骨干<br/>(2B / 7B / 72B)"]
    VLM --> RS["自生成推理<br/>(next-token prediction)"]
    VLM --> AT["固定数量的 action tokens"]
    AT --> PJ["投影模块<br/>2 层 MLP + LayerNorm"]
    PJ --> DP["扩散策略 Diffusion Policy<br/>(随机初始化)"]
    RS -->|"最终 embedding<br/>经 FiLM 注入"| DP
    DP --> MLP["末端 MLP 层<br/>输出关节空间动作"]
    LOSS["训练损失<br/>L = L_diff + α·L_ntp"] -.-> DP
    LOSS -.-> RS
```

图依据：论文 §3.1 Architecture / §3.2 Model Design Choices（reasoning injection module、Training objectives）。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | — |
| **arXiv** | [2412.03293](https://arxiv.org/abs/2412.03293) |
| **开源** | 待核实 |

## 实验与评测

- **本页为索引级节点**（Lumina Embodied-AI-Guide 微信专辑）：正文固化定位与开源边界，**未转存原文实验表**。
- **回原文须核对的证据**：本页结论已点明两条读法——回原文须核对：(a) 相对纯 Diffusion Policy 的 **VLM 增益消融**；(b) 去噪步数与控制频率的取舍曲线。两者缺一，都无法判断收益来自语义条件还是动作头。
- **读法：** 先对齐本体、任务集与成功判定，再读任何数字；勿把专辑摘要当实验结论。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **对照工作** | 与纯 Diffusion Policy 对照，差异在是否引入 VLM 语义条件；与 [CogACT](./paper-cogact.md) 同属「大 VLM + 扩散动作头」一支 |
| **横比口径** | 去噪步数不同则实际控制频率不同；跨论文比成功率前必须先对齐推理频率与动作块长度。 |
| **开源状态** | **待核实** — 复现前以项目页 / 官方仓实际链接为准 |

## 结论

Diffusion-VLA 把 DP 多峰优势带入 VLA。

- 去噪步数影响频率
- 与纯 DP 对照 VLM 增益

## 源码运行时序图

**不适用**

## 工程实践

分别复核分类物体、本体和视觉扰动下的同口径指标。

## 局限与风险

不能把有限实机任务推广到任意动态布局。

### 原文核对：证据与适用边界

DiVLA 用自回归理由指导扩散动作；多任务实机和工厂分类是分开的协议。

不能把有限实机任务推广到任意动态布局。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md) — VLM 语义与推理条件进入动作模块，需用消融区分语义骨干和扩散头的收益。
- [Diffusion Policy](../methods/diffusion-policy.md) — 扩散解码关节空间动作，去噪步数、块长度和实际控制频率应一起报告。

- [paper-cogact](./paper-cogact.md)
- [paper-diffusion-policy](./paper-diffusion-policy.md)
- [paper-pi0](./paper-pi0.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-209.md)

- [wechat_lumina_vla_survey_part1_2026-09-20.md](../../sources/blogs/wechat_lumina_vla_survey_part1_2026-09-20.md)
- [arXiv PDF](https://arxiv.org/pdf/2412.03293)：已通读方法部分（实验与附录以略读为准）：§3.1 Architecture、§3.2 Model Design Choices

## 推荐继续阅读

- [arXiv:2412.03293](https://arxiv.org/abs/2412.03293)
