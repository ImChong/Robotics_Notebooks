---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2508.13009"
venue: "arXiv 2025"
summary: "Generates interactive videos in real time via few‑step autoregressive diffusion, addressing the long inference time of existing models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2508_13009_matrix-game-2-0-an-open-source-real-time.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str_arxiv_2508_13009.md
  - ../../sources/repos/matrix-game-4.md
  - ../../sources/sites/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str-project.md
original:
  - ../../sources/papers/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str_arxiv_2508_13009.md
authors:
  - "Xianglong He"
  - "Chunli Peng"
  - "Zexiang Liu"
  - "Boyang Wang"
  - "Yifan Zhang"
  - "Qi Cui"
  - "Fei Kang"
  - "Biao Jiang"
  - "Mengyin An"
  - "Yangyang Ren"
  - "Baixin Xu"
  - "Hao-Xiang Guo"
  - "Kaixiong Gong"
  - "Size Wu"
  - "Wei Li"
  - "Xuchen Song"
  - "Yang Liu"
  - "Yangguang Li"
  - "Yahui Zhou"
---

# Matrix-Game 2.0

**Matrix-Game 2.0: An Open-Source, Real-Time, and Streaming Interactive World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 034/571** 篇，分组 **113 Interactive World Models & Game Engines**。

> 署名核对（2027-01-02）：[arXiv:2508.13009v5 作者元数据](https://arxiv.org/abs/2508.13009v5)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Generates interactive videos in real time via few‑step autoregressive diffusion, addressing the long inference time of existing models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Generates interactive videos in real time via few‑step autoregressive diffusion, addressing the long inference time of existing models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["数据: Unreal Engine + 游戏环境(Script Hook 插件)采集<br/>RGB 帧与键鼠动作同步 (逾 120 万视频片段)"] --> B["基础模型训练<br/>Wan I2V 去文本分支 + 动作模块"]
    I["单张参考图像"] --> E["3D Causal VAE 编码器 + CLIP 图像编码器"]
    E --> B
    K["动作: 键盘离散动作(cross-attention, RoPE)<br/>鼠标连续视角(拼接 latent -> MLP -> 时间自注意力)"] --> B
    B --> C["双向基础模型 (teacher)"]
    C --> D["学生初始化: ODE 轨迹回归<br/>块级因果 mask 的因果学生"]
    D --> F["DMD + Self-Forcing 蒸馏<br/>学生用自身生成的历史帧作条件"]
    F --> G["少步自回归扩散模型<br/>滚动 KV-cache (固定长度, 淘汰最旧 token)"]
    G --> H["3D VAE 解码器 -> 实时流式长视频"]
```

图依据：论文 §3.2 数据采集、§4.1 Foundation Model Architecture、§4.2 Real-time Interactive Auto-Regressive Video Generation / Fig.6–Fig.9

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 034/571 |
| 分组 | 113 Interactive World Models & Game Engines |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2508.13009> |

## 核心机制（归纳）

模型逐块去噪游戏视频潜变量，将键鼠编码作为时序条件，并复用生成与解码缓存。

## 评测与指标

表 3 在单 H100 上从 VAE 缓存版 15.49 FPS，经减半动作模块至 21.03 FPS，再将去噪由四步改三步达到 25.15 FPS。Minecraft 场景一致性 0.80，Oasis 为 0.84。野外图像对照未直接使用 Minecraft 键鼠准确度指标。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

在单 H100 的公开基准设置中，缓存、动作模块裁剪和去噪步数共同决定帧率。

- 复现时固定版本到 Matrix-Game-2 子目录。
- 记录生成块长度、去噪步数和缓存配置。
- 按训练场景与野外首图分别验证画面稳定性和键鼠响应。

## 原文核对

通读正文第 1–6.1 节、表 1–3 与图 1–15。

[论文 PDF](https://arxiv.org/pdf/2508.13009v5) · [原文归档](../../sources/papers/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str_arxiv_2508_13009.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as inference_streaming.py
  participant V as Wan VAE 和 CLIP
  participant P as CausalInferenceStreamingPipeline
  participant M as WanDiffusionWrapper
  participant O as 输出视频
  A->>V: 编码首帧和视觉条件
  A->>P: 传入噪声、首帧条件和键鼠条件
  P->>M: 逐块以因果缓存作去噪
  M->>P: 返回新块潜变量
  P->>V: 用流式解码器和缓存生成帧
  P->>O: 写入输出目录
```

入口固定到 Matrix-Game-2 子目录。流式示例从首帧构造条件，键鼠条件随潜变量块更新。

> 核对依据（2026-12-09）：[`SkyworkAI/Matrix-Game@51913b2b`](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2) · [`Matrix-Game-2/README.md`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/README.md)、[`Matrix-Game-2/inference_streaming.py`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/inference_streaming.py)、[`Matrix-Game-2/pipeline/causal_inference.py`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/pipeline/causal_inference.py)。

## 工程实践

分报首帧延迟、稳态 FPS 与长序列记忆。六帧缓存与九帧缓存的消融只支持该模型配置的取舍。

## 常见误区与局限

交互准确度在已定义动作语义的训练域评估。野外首图结果主要展示泛化外观。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str_arxiv_2508_13009.md)
- [官方源码及版本](../../sources/repos/matrix-game-4.md)
- [官方项目页核对](../../sources/sites/sa-2508-13009-matrix-game-2-0-an-open-source-real-time-and-str-project.md)
- [`sources/papers/sun_awesome_wm_2508_13009_matrix-game-2-0-an-open-source-real-time.md`](../../sources/papers/sun_awesome_wm_2508_13009_matrix-game-2-0-an-open-source-real-time.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2508.13009>
- [arXiv PDF](https://arxiv.org/pdf/2508.13009)：已通读方法部分（实验与附录以略读为准）：§3 数据采集管线、§4 Methods（4.1–4.2）、§5.1 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2508.13009)
