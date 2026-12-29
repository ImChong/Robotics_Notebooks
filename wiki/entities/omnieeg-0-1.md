---
type: entity
project_id: omnieeg-0-1
tags: [eeg, bci, neuroscience, foundation-model, self-supervised-learning]
status: complete
updated: 2026-12-29
project: https://omni-intel.cn/omnieeg-0.1
code: https://github.com/Omni-Intel/OmniEEG-0.1
weights: https://huggingface.co/omni-intel/OmniEEG-0.1
summary: "OmniEEG-0.1 是面向异构头皮 EEG 电极配置的表征模型：模板 Brain_Atlas 灵敏度与电极几何结合时空 patch encoder；公开 Large 282M encoder 权重及非商用推理代码，官网冻结探针结果非通用在线解码或临床证据。"
original:
  - ../../sources/repos/omnieeg-0-1.md
  - ../../sources/models/omnieeg-0-1.md
  - ../../sources/sites/omnieeg-0-1.md
sources:
  - ../../sources/repos/omnieeg-0-1.md
  - ../../sources/models/omnieeg-0-1.md
  - ../../sources/sites/omnieeg-0-1.md
related:
  - ../methods/unified-multimodal-tokens.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-universal-brain-model.md
---

# OmniEEG-0.1：基于脑空间先验的头皮 EEG 基础模型

## 一句话定义

Omni-Intel 的头皮脑电表征 encoder，让不同电极数量、位置和时窗共用一个 Transformer，通过 Brain_Atlas 脑区敏感度与实际电极时空 patch 学习特征，供下游任务读出。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EEG | Electroencephalography | 头皮电位时间序列 |
| BCI | Brain-Computer Interface | 脑机接口，需另行验证任务闭环 |
| ROI | Region of Interest | atlas 中的脑区 |
| CAR | Common Average Reference | 公共平均参考 |
| MSE | Mean Squared Error | 均方误差 |
| B-ACC | Balanced Accuracy | 分类各类别 recall 的均值 |
| PCA | Principal Component Analysis | 降维，用于作者的表征分析 |

## 为什么重要

对机器人感知的类比：传感器位置影响读数，给 encoder 显式物理位置先验，比假设不同采集布局是完全相同向量更有意义。这不是机器人运动控制器，也没有从脑电直接输出关节目标、无需校准的脑机闭环或临床用途证明。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | Omni-Intel（Omni-Intelligence，项目方） |
| 原始资料 | [技术说明/评测](https://omni-intel.cn/omnieeg-0.1)，源码与模型卡；截至 2026-12-29 未核实独立模型技术报告/arXiv；OmniEEG-Bench 论文不是该模型的训练报告 |
| 已发布型号 | Large encoder 281,605,120 FP32 parameters（约 282M）、22 层、width 1024、16 heads、200 Hz；非 gated |
| 输入与输出 | EEG [B,C,T] + 电极名称或 [C,3]/[B,C,3] 坐标（米）；[B,C,H,1024] token、[B,C,H] mask；或 mask mean [B,1024] |
| 权重 | model.safetensors 1,126,449,496 B；brain_atlas_forward.safetensors 257,447,650 B；两者约 1.384 GB 非实际 VRAM；模型无下游训练头 |
| 许可 | 源码与权重 CC BY-NC 4.0；非商用，不等同 MIT/Apache |
| 开放边界 | 推理 backbone、空间映射、参考读出头及测试；未放出完整预训练脚本/数据 manifest/benchmark 训练 weights |

## 核心原理

### 电极布局适配与时间 patch

1. 原始 EEG 输入要求已到 200 Hz；每窗每导在有效值上用 FP64 anchor-centered z-score，±15 截断；flat/dead、nonfinite、用户标记的无效导联会屏蔽；100 个点（0.5 s）形成 patch，余数截断，<100 点补到一个 patch。
2. 标准 EEG 名称解析支持 10-05/10-20、旧 T3–T6 等 alias 与双极对；双极电极采用坐标中点近似，并不代表导联真实电场差。也可自定义米制 3D 坐标。
3. BrainAtlasForward 使用冻结四层头模型，先对齐 head/MRI、必要时投影模板头皮，以八邻点 0.02 m Gaussian 加权插值 signed gain（0.2 mm 内 exact），计算每个 ROI 的三方向能量均值开方再最大值归一化，形成 [C,166] 敏感性先验。它描述各导联对模板脑区的敏感性，不是逆解每个脑区的脑活动。默认 template_car，CPU 模板不随 `model.to("cuda")` 转移。
4. 几何 MLP + atlas sensitivity 线性映射在 fusion 形态下叠加小残差；加 0.5 s 对应的时间正弦编码，与每导波形 patch 投影结合，22 层非因果 Pre-LN Transformer 处理有效 token。输出保留原导联和时间轴，不输出 166 ROI 时序。

### 训练目标（官网技术说明，非公开实现）

作者以 1/f 功率低频主导误差为动机，mask 部分 EEG 后预测全信号各频带标准化 log power；五频带分别权重 20%（频域目标份额）。官网 scaling 图例另描述该组验证损失为波形 MAE 与六频带 pooled MSE 之和，完整训练损失、六带定义、训练权重与真实配方尚未以源码或独立技术报告核实，不能将两种口径直接合并。

```mermaid
flowchart TB
  EEG["不同导联布局的头皮 EEG"]
  Patch["每导归一化 + 100 sample patch"]
  Geo["电极名或米制坐标"]
  Atlas["模板 forward gain → 166 ROI 灵敏度"]
  Pos["几何与 atlas 融合 + 时间编码"]
  Mask["训练: 部分输入 mask"]
  Backbone["共享时空 Transformer"]
  Pred["训练: 频带功率预测"]
  Tokens["公开推理: 每导每窗 tokens + mask"]
  Readout["训练任务头 / 研究评测"]
  EEG --> Patch --> Mask --> Backbone
  Geo --> Atlas --> Pos --> Backbone
  Backbone --> Pred
  Patch --> Backbone --> Tokens --> Readout
```

## 源码运行时序图

固定仓库 [860c335](https://github.com/Omni-Intel/OmniEEG-0.1/tree/860c335eb6804713795b92f945f65f379c8c658d)，对应模型卡固定 revision [c3c4215](https://huggingface.co/omni-intel/OmniEEG-0.1/tree/c3c421514ab48bccb42bb7db9c7b5be9fdde189a)。按 `modeling.py`、`brain_atlas.py`、`montage.py`、`heads.py` 静态核查：

```mermaid
sequenceDiagram
    autonumber
    participant U as Research caller
    participant M as OmniEEG.from_pretrained
    participant A as BrainAtlasForward CPU
    participant F as OmniEEG.forward
    participant E as EEGTransformerEncoder
    participant H as Optional readout
    U->>M: Load config and checkpoint at revision
    M->>A: Load atlas template and metadata
    M-->>U: Encoder with strict state dict
    U->>F: EEG tensor and layout information
    F->>F: Normalize and build valid masks
    F->>A: encode_layout and map_layout
    A-->>F: Electrode positions and ROI prior
    F->>F: Add waveform tokens and spatial temporal offsets
    F->>E: Masked valid sequence
    E-->>F: Patch embeddings
    F-->>U: Per-channel tokens and boolean mask
    U->>H: Train or apply chosen readout with valid mask
```

`extract_features` 可对有效 token 取均值；PatchFlattenHead 固定 C,H,D，AttentivePoolHead 支持可变 C,H。固定电极可预先算 `pos_mri,atlas_prior`。4 s/19 导示例按源码推导输出 [2,19,8,1024]，不是实际运行结果；7 个 Python 文件 AST 通过、atlas 166 ID 与 config 对齐，未运行 PyTorch 或下载 1.384 GB 权重。

## 评测与证据

### 自报数据规模与冻结 encoder

作者网页称 collection 91,409 h、830 数据条目、五域（1–260 导）；排除下游微调和评估数据集再做预训练。未公开完整实际预训练入选时长/manifest，不能把 collection 全量当实际训后小时。作者站点各项详细说明见[原始归档](../../sources/sites/omnieeg-0-1.md)。

| 官方主页 boards JSON | 任务数/模型数 | OmniEEG 平均名次（越低越好） | 位次 |
|---|---:|---:|---:|
| NeuralBench，flatten + linear | 33/10 | 2.1212 | 1 |
| NeuralBench，attentive pooling | 33/9 | 3.0000 | 3 |
| OmniEEG-Bench，flatten + linear | 42/12 | 3.1190 | 1 |
| OmniEEG-Bench，attentive pooling | 41/11 | 3.3415 | 1 |

按官方站点冻结 encoder、训练读出、共同任务等权平均。我们复算每项 rank 的平均与 JSON 一致；并非独立训练。NeuralBench 自报矩阵（revision1192）保留了 depression_diagnosis 与 Top-5 retrieval 等字段，Meta v2 论文移除了该 EEG 任务并换 retrieval rank AUC，协议版本未对齐，不与其 AP-FT 主榜直接比较。OmniEEG-Bench 自报共同任务少于论文规定的 58 tasks，不能称全量第一。

### 演示边界

- THINGS-EEG2 视觉检索微调：200 候选概念、同一人的重复观看 EEG 平均，Top-1 70%、Top-5 92.5%。生成画面由检索概念引导，并非逐像素读取看到的图像。
- 阅读帮助用户研究 17/21（81%）是有明确偏好者选择 EEG+gaze 的比例，不是检测意图准确率；睡眠、癫痫、情绪和驾驶为录制/拟合回放或示意，不是临床实时诊断验证。
- 四个检查点、16 人随机八/八组，每人 32 段：128 PCA 维归一化 Wasserstein-1 下降 8.38%，但原始距离上升 7.68%；不证明个体隐私或身份消除。官网 scaling 图的 TUEV、SEED 结果不完全单调且没有公布完整预训练复现实验。

## 与 Universal Brain Model 的差异

| 轴 | OmniEEG-0.1 | [Meta Universal Brain Model](./paper-universal-brain-model.md) |
|---|---|---|
| 设备 | 头皮 EEG，不同 montage | EEG、MEG、iEEG、fMRI、fNIRS 分设备前端 |
| 空间 | 电极几何 + 166D atlas 模板敏感度 | 分设备位置、种类/方向等位置嵌入 |
| 目标 | 官网描述 mask + 频带等权标准化功率 | MAE + RVQ/MSE 信号恢复；配对刺激特征预测 |
| 公开权重 | Large 282M encoder | 四种子集权重，Base 85M encoder + 投影，论文 large 暂缺 |
| 读出 | 站点冻结 encoder 榜 | 论文主榜全量微调（AP-FT） |
| 许可 | 源码和权重 CC BY-NC | 源码 MIT，权重 CC BY-NC |

## 结论

**OmniEEG-0.1 的可核实工程价值是提供异构头皮电极布局的统一表示接口与 282M 可下载 backbone。**

- 新电极必须正确提供坐标或支持的名称；不保证对任意设备自动准确，采样率须先对齐。
- 物理空间先验、时间编码与真实信号 token 保留是其可复用机制，而非已解决脑区实时逆解。
- 读出头和划分会改变排序；不以任意两份不同 benchmark 的显著性或排名判断模型优劣。
- 当前开放的仅 encoder/映射/参考头；下载许可能核实，不等于训练结果可独立复现。
- BCI 应用还需重新定义校准、非侵入式连续输入、延迟、误触、受试者独立评估，不声称能控制机器人或诊断。

## 工程实践与局限

- 初试固定 montage、200 Hz、有效长度 mask；比较冻结 linear / attentive 任务头并记录训练、验证和 held-out subject 划分，避免 flatten 的固定 C/H 形状混用。
- 官方输入为窗口式双向注意力，不是低延迟流式 causal decoder；0.5 s patch 本身不代表实测端到端 BCI latency。
- 模板空间、reference、电极位置误差和传感噪声影响真实转移；须验证目标群体和设备，严禁把研究结果视为个体医疗建议。
- 未公开完整预训练代码和实际数据 manifest；代码/权重非商用，不能用于商业部署而不核实授权。

## 关联页面

- [统一多模态 Token](../methods/unified-multimodal-tokens.md) — 时空 token、前端与共享 encoder
- [AI 基准评测](../methods/ai-benchmark-evaluation.md) — readout、数据分割与排名口径
- [Universal Brain Model](./paper-universal-brain-model.md) — 五设备联合模型及 NeuralBench 比较边界

## 推荐继续阅读

- [OmniEEG 官方技术说明](https://omni-intel.cn/omnieeg-0.1)
- [固定代码](https://github.com/Omni-Intel/OmniEEG-0.1/tree/860c335eb6804713795b92f945f65f379c8c658d)
- [官方模型卡](https://huggingface.co/omni-intel/OmniEEG-0.1)

## 参考来源

- [官网技术与 benchmark 归档](../../sources/sites/omnieeg-0-1.md)
- [源码归档](../../sources/repos/omnieeg-0-1.md)
- [模型卡及公开权重归档](../../sources/models/omnieeg-0-1.md)
