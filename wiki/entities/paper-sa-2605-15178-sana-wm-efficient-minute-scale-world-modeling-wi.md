---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2605.15178"
venue: "arXiv 2025"
summary: "Efficient minute-scale world modeling with hybrid linear diffusion transformer."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_15178_sana-wm-efficient-minute-scale-world-mod.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi_arxiv_2605_15178.md
  - ../../sources/repos/sana-robot.md
  - ../../sources/sites/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi-project.md
original:
  - ../../sources/papers/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi_arxiv_2605_15178.md
authors:
  - "Haoyi Zhu"
  - "Haozhe Liu"
  - "Yuyang Zhao"
  - "Tian Ye"
  - "Junsong Chen"
  - "Jincheng Yu"
  - "Tong He"
  - "Song Han"
  - "Enze Xie"
---

# SANA-WM

**SANA-WM: Efficient Minute-Scale World Modeling with Hybrid Linear Diffusion Transformer** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 151/571** 篇，分组 **47 General Foundation World Models**。

> 署名核对（2027-01-02）：[arXiv:2605.15178v1 作者元数据](https://arxiv.org/abs/2605.15178v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Efficient minute-scale world modeling with hybrid linear diffusion transformer.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Efficient minute-scale world modeling with hybrid linear diffusion transformer.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  A["数据管线 (§4)<br/>7 个开源视频源 → 度量尺度 6-DoF 位姿标注<br/>(VIPE + Pi3X / MoGe-2)，DL3DV 经 3DGS 渲染 + DiFix3D 增强<br/>过滤与场景静态描述 → 213K clip"] --> B["Stage 1：VAE 适配<br/>换用 LTX2-VAE，微调 50k 步"]
  B --> C["Stage 2：混合架构适配<br/>SANA-Video → Hybrid GDN/Softmax<br/>先在短片段上优化"]
  C --> D["Stage 3：分钟级扩展 + 动作条件<br/>Dual-Branch Camera Control"]
  D --> E["Stage 4：Chunk-Causal 微调<br/>self-forcing 蒸馏到 4 步去噪<br/>softmax 层加 attention sink + 局部时间窗"]
  F["相机条件：粗分支 UCPE（潜帧级 6-DoF 位姿）<br/>+ 细分支 Plücker mixing（VAE stride 内 8 个原始帧）"] --> D
  G["主干 (Fig.2)：文本 / 视频 / 位姿 token<br/>交替 GDN 与 softmax attention 块<br/>(每 4 块换一个 softmax)"] --> C
  E --> H["Stage-1 SANA-WM 输出视频"]
  H --> I["Stage-2 Refiner (§3.4)<br/>截断 σ flow matching (σ_start=0.9)<br/>条件：文本 / 相机 / 参考图，LTX-2 + LoRA"]
```

图依据：论文 §3.1–3.4、§4 / Fig.2、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 151/571 |
| 分组 | 47 General Foundation World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2605.15178> |
| 项目页 | <https://nvlabs.github.io/Sana/WM/> |

## 核心机制（归纳）

SANA-WM 用混合 GDN 与稀疏分布的标准注意力生成分钟视频，结合两种频率的相机条件和可选细化。

## 评测与指标

LTX2 压缩后用 15 层逐帧 GDN 和 5 层 softmax。UCPE 在潜帧级跟随相机，Plücker 逐原始帧补足 VAE 的 8 帧步幅。表 2 的难路径旋转误差由 10.02° 经 refiner 降至 8.34°，占用从 51.1 GB 升至 74.7 GB。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

相机跟随、重访稳定度和生成成本取决于使用的推理变体。

- 按双向、分块因果和蒸馏模式分别记录结果。
- 把去噪时间与 VAE 解码时间分开。
- 使用已对齐的位姿误差与回访指标验收。

## 原文核对

通读第 1–6 节、图 2–7、表 1–4 与附录 A–G，含长视频 refiner、位姿标注、量化与评测协议。

[论文 PDF](https://arxiv.org/pdf/2605.15178v1) · [原文归档](../../sources/papers/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi_arxiv_2605_15178.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as run_sana_wm.sh
  participant E as inference_sana_wm.py
  participant P as SANA-WM pipeline
  participant M as Stage 1 与 refiner
  participant O as 视频输出
  S->>E: 传入首帧、提示、相机轨迹与检查点
  E->>P: 准备裁剪图像和相机内外参
  P->>M: 以射线条件采样视频潜变量
  M->>P: 返回经过可选细化的潜变量及解码结果
  E->>O: 写入生成视频
```

图覆盖 SANA-WM 相机控制离线推理。仓库另有流式脚本，输出节奏与本路径应分别测试。

> 核对依据（2026-12-09）：[`NVlabs/Sana@f348d414`](https://github.com/NVlabs/Sana/tree/f348d414272a80c3786f8236a7e7098d69dfe404) · [`docs/sana_wm.md`](https://github.com/NVlabs/Sana/blob/f348d414272a80c3786f8236a7e7098d69dfe404/docs/sana_wm.md)、[`inference_video_scripts/wm/run_sana_wm.sh`](https://github.com/NVlabs/Sana/blob/f348d414272a80c3786f8236a7e7098d69dfe404/inference_video_scripts/wm/run_sana_wm.sh)、[`inference_video_scripts/wm/inference_sana_wm.py`](https://github.com/NVlabs/Sana/blob/f348d414272a80c3786f8236a7e7098d69dfe404/inference_video_scripts/wm/inference_sana_wm.py)。

## 工程实践

图 7 的 RTX 5090 NVFP4 约 34 秒对应蒸馏 DiT 去噪，另有 VAE 解码。附录 D 的位姿经 Pi3X 和 Sim(3) 对齐，回访分数单列。长序列缺显式 3D 记忆，动态场景仍可能漂移。

## 常见误区与局限

缺乏显式三维场景记忆。动态场景、稀有视角及更长序列可能出现漂移。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi_arxiv_2605_15178.md)
- [官方源码及版本](../../sources/repos/sana-robot.md)
- [官方项目页核对](../../sources/sites/sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi-project.md)
- [`sources/papers/sun_awesome_wm_2605_15178_sana-wm-efficient-minute-scale-world-mod.md`](../../sources/papers/sun_awesome_wm_2605_15178_sana-wm-efficient-minute-scale-world-mod.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.15178>
- [arXiv PDF](https://arxiv.org/pdf/2605.15178)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–3.4）、§4 Data Pipeline；§5 实验与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.15178)
