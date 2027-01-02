---
type: entity
tags: [paper, vla, tactile, dexterous-manipulation, world-model, mot, pku, baai, corl-2026]
status: complete
updated: 2027-01-02
arxiv: "2609.09119"
venue: "CoRL 2026"
code: https://github.com/AureleoPKU/DeCAL
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
  - ../concepts/contact-rich-manipulation.md
  - ./paper-sa-2605-07308-at-vla-adaptive-tactile-injection-for-enhanced-f.md
  - ./paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md
  - ./paper-fwbc-vla.md
sources:
  - ../../sources/papers/decal_arxiv_2609_09119.md
  - ../../sources/sites/decal.md
  - ../../sources/repos/decal.md
original: ../../sources/papers/decal_arxiv_2609_09119.md
summary: "DeCAL（arXiv:2609.09119，CoRL 2026，北大/BAAI）：MoT 统一理解/视触想象/动作；接触感知门控 + latent co-imagination；六项真机 mean SR 71%、PSR 83.4%；GitHub + ModelScope 已开源。"
authors:
  - "Yankai Fu"
  - "Ning Chen"
  - "Junkai Zhao"
  - "Heng Zhang"
  - "Guocai Yao"
  - "Pengwei Wang"
  - "Zhongyuan Wang"
  - "Shanghang Zhang"
---

# DeCAL：接触感知灵巧 VLA

**DeCAL**（*Towards Physically-Grounded Dexterous Vision-Language-Action Models via Contact-Aware Latent Co-Imagination*，[arXiv:2609.09119](https://arxiv.org/abs/2609.09119)，[项目页](https://aureleopku.github.io/DeCAL/)，[代码](https://github.com/AureleoPKU/DeCAL)，CoRL 2026）由 **北京大学** 与 **北京智源人工智能研究院（BAAI）** 的 Yankai Fu、Ning Chen、Shanghang Zhang 等提出：灵巧操作 **接触丰富、遮挡严重**，同质多模态拼接的 VLA 难以 **自适应触觉注入** 与 **显式物理动力学**。DeCAL 用 **Mixture-of-Transformers（MoT）** 统一理解、想象与动作，并引入 **接触感知门控** 与 **视触 Latent Co-Imagination**。

> 署名核对（2027-01-02）：[arXiv:2609.09119v1 作者元数据](https://arxiv.org/abs/2609.09119v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**灵巧 VLA 需要分专家的理解/想象/动作，再用接触门控决定何时信触觉，并用联合 latent 想象补视觉看不见的动力学。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DeCAL | Contact-Aware Latent Co-Imagination | 本文框架 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MoT | Mixture-of-Transformers | 分专家架构 |
| PSR | Progress Success Rate | 任务进展成功率；本文 83.4% |
| SR | Success Rate | 端到端成功率；六项任务均值 71% |
| OOD | Out-of-Distribution | 四类未见场景泛化评测 |

## 为什么重要

- **触觉不是常驻通道：** Adaptive Visuo-Tactile Fusion 用 **接触感知门控** 动态决定触觉何时、何处进入，避免始终拼接导致噪声与过拟合。
- **想象要联合视触：** Co-Imagination 同时建模视觉与触觉未来，给策略 **隐式物理世界知识**，对齐「触觉世界模型 VLA」主线。
- **数字与开源齐备：** 六项真机接触丰富任务 **71% SR / 83.4% PSR**；[GitHub](https://github.com/AureleoPKU/DeCAL) + [ModelScope 数据](https://www.modelscope.cn/datasets/Aureleo/DeCAL_dataset) 已发布。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 北京大学；北京智源人工智能研究院（BAAI） |
| **会议** | CoRL 2026 |
| **骨干** | 基于 InternVLA-A1-3B 初始化 |
| **开源** | **已开源** — 代码 Apache-2.0；数据集 ModelScope；预训练自 Hugging Face 下载 |

## 流程总览

```mermaid
flowchart TB
  vis[视觉 + 语言] --> mot[MoT 专家池]
  tac[触觉] --> gate[接触感知门控]
  gate --> mot
  mot --> und[理解专家]
  mot --> img[视触 Co-Imagination 专家]
  mot --> act[臂–手动作专家]
  und --> img
  img --> act
  act --> cmd[协调臂手动作]
```

## 核心原理

1. **MoT 分工：** 理解、视触想象、动作生成各用专家，跨专家信息流动而非单塔硬融合。
2. **接触感知门控：** 根据接触状态调节触觉贡献——非接触阶段降权，接触相位强化，缓解 [AT-VLA](./paper-sa-2605-07308-at-vla-adaptive-tactile-injection-for-enhanced-f.md) 同类「何时注入」问题但采用 co-imagination 框架。
3. **Latent Co-Imagination：** 联合预测视觉与触觉 latent 动态，使策略在严重遮挡下仍保有 **交互演化** 的内部模型。
4. **物理接地：** 目标不是多模态对齐分数，而是 **接触丰富任务** 上的成功率与 OOD 稳健性。

## 源码运行时序图

官方仓 [AureleoPKU/DeCAL](https://github.com/AureleoPKU/DeCAL)（归档见 [sources/repos/decal.md](../../sources/repos/decal.md)）：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Env as conda 环境<br/>Python 3.10 + CUDA 12.8
    participant HF as Hugging Face<br/>InternVLA-A1-3B
    participant Data as ModelScope<br/>DeCAL_dataset
    participant Launch as launch/decal_finetune.sh
    participant Train as lerobot_train.py
    Dev->>Env: pip install -e .
    Dev->>HF: hf download 预训练骨干
    Dev->>Data: 下载/准备数据集
    Dev->>Launch: 配置 MASTER_ADDR / PROC_PER_NODE
    Launch->>Train: 分布式微调 DeCAL
    Train-->>Dev: checkpoint + 评测
```

- **最短复现：** conda 环境 → 安装依赖 → 下载 InternVLA-A1-3B → 拉 ModelScope 数据 → `launch/decal_finetune.sh`。
- **注意：** Qwen3-VL、Cosmos Tokenizer 权重首次运行自动下载；真机评测需自备臂手与触觉硬件栈。

## 实验与评测

- **六项真机接触丰富灵巧任务：** 平均 **SR 71%**，**PSR 83.4%**（项目页 / README Highlights）。
- **OOD：** 四类未见设定仍报告强泛化（细节以 PDF 为准）。
- **对照：** 相对同质融合 VLA 与无 co-imagination 变体，增益集中在 **接触相位** 与 **遮挡** 场景。

## 与其他工作对比

| 对照路线 | 差异 |
|----------|------|
| [AT-VLA](./paper-sa-2605-07308-at-vla-adaptive-tactile-injection-for-enhanced-f.md) | 同样问「触觉何时注入」，但 AT-VLA 是自适应注入本身；DeCAL 把门控接到 **生成式 co-imagination** 上，触觉既进策略也进想象。 |
| [ContactWorld](./paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md) | 同属视触世界模型线，侧重「世界模型里什么最重要」的消融口径；DeCAL 侧重把该表征以 MoT 专家形式接进可执行 VLA。 |
| [FWBC-VLA](./paper-fwbc-vla.md) / ForceVLA 类 | 通道是 **力/力矩** 低维量；DeCAL 用 **高维触觉** 并预测其 latent 未来，适配遮挡重的灵巧相位。 |
| 同质融合 VLA（触觉常驻拼接） | 论文的对照增益集中在 **接触相位** 与 **遮挡** 场景，说明常驻拼接会引入非接触阶段的噪声。 |
| 无 co-imagination 消融 | 去掉联合想象后在接触丰富任务上退化，是「想象要联合视触」这一主张的直接支撑；定量表格见原文（[参考来源](#参考来源)）。 |

## 结论

**DeCAL 把触觉世界模型写进 VLA 的方式是「门控注入 + 联合想象」，而不是永久拼接触觉通道或单独训一个判别头。**

1. **MoT 是工程必需** — 理解/想象/动作梯度需求不同，单塔易互相干扰。
2. **门控解决何时信触觉** — 与 [ContactWorld](./paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md) 等同触达线，DeCAL 卖点在 **生成式 co-imagination**。
3. **71% / 83.4% 是真机锚点** — 读 PSR 与 SR 差别：进展 vs 完全成功。
4. **InternVLA 初始化** — 复现需接受大模型依赖与 GPU 成本。
5. **数据在 ModelScope** — 国内镜像友好；国际用户注意访问路径。

## 工程实践

| 项 | 建议 |
|----|------|
| 何时用 | 灵巧、遮挡重、接触相位关键的任务型 VLA |
| 硬件 | 需可靠触觉流与臂手同步；具体平台见论文 |
| 训练 | `launch/decal_finetune.sh`；多卡需改 `PROC_PER_NODE` |
| 与 ForceVLA / FWBC | 那些偏 **力/力矩**；DeCAL 偏 **高维触觉想象** |

## 局限

- **触觉传感噪声与漂移**：论文 §7 指出方法依赖准确触觉感知，传感器噪声、标定误差与模型漂移会在长时程或高负载操作下引起性能下降。
- **遥操作缺少指尖力反馈**：数据采集遥操作不向操作员提供指尖力反馈，可能延迟接触调整并限制触觉示范质量。
- **尚未进行大规模视触预训练**：当前仅在任务级示范上微调，尚未充分利用跨任务大规模视触灵巧数据集做预训练。

## 关联页面

- [Manipulation](../tasks/manipulation.md) — 视触想象与接触门控的效用最终需在遮挡、接触丰富的操作任务中验证。

- [VLA](../methods/vla.md)
- [AT-VLA](./paper-sa-2605-07308-at-vla-adaptive-tactile-injection-for-enhanced-f.md)
- [ContactWorld](./paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md)

## 参考来源

- [`decal_arxiv_2609_09119.md`](../../sources/papers/decal_arxiv_2609_09119.md)
- [`decal.md`](../../sources/sites/decal.md)
- [`decal.md`](../../sources/repos/decal.md)
- [arXiv:2609.09119](https://arxiv.org/abs/2609.09119)

## 推荐继续阅读

- [DeCAL GitHub](https://github.com/AureleoPKU/DeCAL)
- [ModelScope 数据集](https://www.modelscope.cn/datasets/Aureleo/DeCAL_dataset)
- [原文 PDF](https://arxiv.org/pdf/2609.09119)
