---
type: entity
tags: [paper, latent-action, vla, empirical-study, fudan, xiaomi]
status: complete
updated: 2027-01-02
original:
  - ../../sources/papers/latent_actions_matter_arxiv_2608_19613.md
arxiv: "2608.19613"
code: https://github.com/XizoB/What-Matters-for-Latent-Actions-in-Robot-Learning
related:
  - ../methods/vla.md
  - ./paper-sa-2601-05230-learning-latent-action-world-models-in-the-wild.md
  - ../methods/imitation-learning.md
  - ../entities/libero-benchmark.md
  - ../overview/video-contact-control-10-papers-technology-map.md
sources:
  - ../../sources/papers/latent_actions_matter_arxiv_2608_19613.md
  - ../../sources/sites/latent-actions-matter.md
  - ../../sources/repos/latent-actions-matter.md
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
summary: "Latent Actions 实证研究（arXiv:2608.19613）：统一 41 项 LAM 设计；LAPO/ΔDINO 强基线；VLM+潜动作微调更强初始化；GitHub+HF 已开源。"
authors:
  - "Xizhou Bu"
  - "Qingda Hu"
  - "Lei Zhou"
  - "Lingfeng Zhang"
  - "Yingbo Tang"
  - "Zihao Liu"
  - "Xinyi Tao"
  - "Zhiqiang Ma"
  - "Qingqiu Huang"
  - "Chufeng Tang"
  - "Hongbo Wang"
  - "Jing Zhang"
  - "Jiayi Ma"
  - "Hangjun Ye"
  - "Wei Li"
  - "Xiaoshuai Hao"
---

# What Matters for Latent Actions

**What Matters for Latent Actions in Robot Learning**（[arXiv:2608.19613](https://arxiv.org/abs/2608.19613)，[代码](https://github.com/XizoB/What-Matters-for-Latent-Actions-in-Robot-Learning)）——复旦大学；清华大学；小米 EV 等。

> 署名核对（2027-01-02）：[arXiv:2608.19613v2 作者元数据](https://arxiv.org/abs/2608.19613v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**潜动作研究需要从模型炫技回到可比实验——41 项设计一次看清。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LAM | Latent Action Model | 从无标注视频学紧凑动作代理 |
| LAPO | Latent Action Pretraining from Observations | IDM-FDM 自监督潜动作框架 |
| VLM | Vision-Language Model | 可在下游物理动作前通过潜动作微调增强时空理解的视觉语言基座 |
| JAP | Joint Latent-Action Prediction | 潜动作与物理动作并行预测头 |

## 为什么重要

- 纳入 [具身智能小站 2026-08-22 十篇盘点](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md) 的「视频→接触→控制→VLA 持续学习」主线。
- 开源状态（入库日）：**已开源**。

## 核心原理
| 项 | 内容 |
|----|------|
| **机构** | 复旦大学；清华大学；小米 EV 等 |
| **出处** | arXiv:2608.19613（2026-08） |
| **开源** | **已开源** |

### 流程总览

```mermaid
flowchart LR
  s1[Stage I 无标注视频 LAM] --> s2[Stage II VLM+潜动作微调]
  s2 --> s3[Stage III 物理动作策略]
  s1 --> bench[LIBERO / LIBERO-Plus / RoboTwin2.0]
```

## 评测

| 项 | 内容 |
|----|------|
| **实证规模** | 统一 autoencoding 框架下 **41 项** 潜动作模型（LAM）设计对照 |
| **考察维度** | 建模范式、目标/正则、集成策略，以及 4 类代理指标 |
| **下游基准** | LIBERO / LIBERO-Plus / RoboTwin2.0 |
| **强基线** | LAPO 与语义帧差 ΔDINO |
| **最优潜动作维度** | **32**（跨 7-DoF / 14-DoF 平台一致） |

- 主要结论：FDM 重建类指标比 probe 类代理指标更可靠地预测下游策略表现；缩放 Stage-II 视频微调持续改善下游。
- 数据出处：[ingest 摘录「41 项设计 / 结论」](../../sources/papers/latent_actions_matter_arxiv_2608_19613.md)；代码与权重已开源（[GitHub](https://github.com/XizoB/What-Matters-for-Latent-Actions-in-Robot-Learning)、[HF `XizoB/LAM`](https://huggingface.co/XizoB/LAM)），逐项数值可按原仓复跑核对。

## 结论

**潜动作设计的可比实证比单点 SOTA 更能指导 VLA/WAM 数据管线。**

- LAPO 与语义帧差 ΔDINO 是强基线
- 潜动作维度 32 跨 7/14-DoF 平台最优
- FDM 重建指标比 probe 更可靠预测下游
- 缩放 Stage-II 视频微调持续改善下游

## 与其他工作对比

| 对比维度 / 工作 | 本文（41 项 LAM 统一实证） | 纯像素 MSE 重建 LAM（体系内对照） | [Learning Latent Action World Models In The Wild](./paper-sa-2601-05230-learning-latent-action-world-models-in-the-wild.md) |
|---|---|---|---|
| 研究定位与框架 | 在统一 autoencoding 框架下横向消融 **41 项 LAM 设计**（LAPO IDM-FDM、ΔDINO 等），服务三阶段 VLA 初始化（Stage I → Qwen3-VL → OpenVLA-OFT） | 同三阶段框架下的像素级重建基线 | 面向野外视频（YoutubeTemporal1B）联合训练冻结 V-JEPA 2-L + IDM + ViT-L 世界模型（WAM 预训练） |
| 关键表征与评估发现 | **LAPO 与语义帧差 ΔDINO** 为强基线；**潜动作维度 32** 在 7-DoF/14-DoF 均最优；**FDM 重建指标** 比 probe 更可靠预测下游 | 易把码本容量浪费在静态纹理或光照抖动上，下游泛化弱于特征差分 | 侧重将潜动作作为通用世界模型控制接口（信息正则化 IDM + AdaLN-zero WM） |
| 评测平台与开源 | LIBERO / LIBERO-Plus / RoboTwin2.0 + Franka 真机（LA-Tuned vs 基线）；**GitHub + HF `XizoB/LAM` 已开源** | 体系内消融对比 | Awesome World Models 清单索引，侧重野外视频前向预测 |

> **核对边界**：据 [latent_actions_matter_arxiv_2608_19613.md](../../sources/papers/latent_actions_matter_arxiv_2608_19613.md) 归档，已通读 `arXiv:2608.19613` 全文并提炼定性/结构对比结论，但各基准（LIBERO / RoboTwin2.0 / Franka）逐项原始成功率数值未转抄至 source 归档，精确数值需查阅原文表格或复跑开源仓库。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant S1 as Stage I LAM 训练
    participant S2 as Stage II VLM 微调
    participant S3 as Stage III OpenVLA-OFT
    participant RW as Franka 真机评测
    Dev->>S1: 无标注视频 IDM-FDM / ΔDINO 等
    S1->>S2: 潜动作监督微调 Qwen3-VL
    S2->>S3: LIBERO / RoboTwin 物理动作头
    S3-->>Dev: 仿真 benchmark 成功率
    S3->>RW: LA-Tuned vs 基线对比
```

## 工程实践

- **三阶段可比评测准则：** 先在 Stage I 对齐表征骨干（推荐 DINO/特征差分代替纯像素 MSE 重建，避免背景杂波主导潜变量），Stage II 独立衡量动作可解码率，Stage III 在统一 OpenVLA-OFT 接口上用下游 LIBERO/真机成功率验收。

## 常见误区或局限

- **像素重建误差低不等于潜动作有效：** 模型可能把码本容量浪费在静态纹理或光照抖动上；必须对码本维数与目标物体运动灵敏度做消融诊断。

## 关联页面
- [vla](../methods/vla.md)
- [paper-sa-2601-05230-learning-latent-action-world-models-in-the-wild](./paper-sa-2601-05230-learning-latent-action-world-models-in-the-wild.md)
- [imitation-learning](../methods/imitation-learning.md)
- [libero-benchmark](../entities/libero-benchmark.md)
- [视频–接触–控制 10 篇技术地图](../overview/video-contact-control-10-papers-technology-map.md)

## 参考来源

- [latent_actions_matter_arxiv_2608_19613](../../sources/papers/latent_actions_matter_arxiv_2608_19613.md)
- [latent-actions-matter](../../sources/sites/latent-actions-matter.md)
- [latent-actions-matter](../../sources/repos/latent-actions-matter.md)
- [wechat_embodied_station_video_contact_control_10_papers_2026-08-22](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)

## 推荐继续阅读

- [arXiv:2608.19613](https://arxiv.org/abs/2608.19613)
- [What Matters for Latent Actions 官方代码](https://github.com/XizoB/What-Matters-for-Latent-Actions-in-Robot-Learning)
