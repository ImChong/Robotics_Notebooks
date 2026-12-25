---
type: entity
project_id: braintoken-1221
title: "BrainToken：跨物种脑信号与行为的离散 Tokenizer"
tags: [baai, neuroscience, tokenization, multimodal, transformer]
status: complete
updated: 2026-12-25
project: https://brainmu.com/braintoken
code: https://github.com/BAAI-Brain-Inspired-Group/braintoken
weights: https://huggingface.co/collections/baai-brain/braintoken-1221
summary: "BrainToken 用同一类卷积—Transformer—产品量化架构，将人、猕猴、小鼠的八类脑与行为模态编码为每 patch 八个离散 ID；四套独立权重已发布，完整 BrainMU 1.0 技术报告与基础模型仍待公布。"
original:
  - ../../sources/repos/braintoken.md
  - ../../sources/sites/braintoken.md
  - ../../sources/models/braintoken-1221.md
sources:
  - ../../sources/repos/braintoken.md
  - ../../sources/sites/braintoken.md
  - ../../sources/models/braintoken-1221.md
related:
  - ../methods/unified-multimodal-tokens.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-universal-brain-model.md
---

# BrainToken：跨物种神经记录与行为时间序列的离散词元

## 一句话定义

把不同神经测量设备及行为变量转换成按时空位置索引的离散码，供重建、冻结特征分析以及未来的 BrainMU 模型使用；它不是解读思想或直接生成机器人控制信号的通用脑模型。

## 英文缩写速查

| 缩写 | 全称 | 用途 |
|---|---|---|
| EEG / iEEG | Electroencephalography / intracranial EEG | 头皮或颅内电活动 |
| MEG | Magnetoencephalography | 脑磁活动 |
| fNIRS | Functional Near-Infrared Spectroscopy | 血红蛋白浓度变化 |
| fMRI | Functional Magnetic Resonance Imaging | BOLD 血氧相关成像 |
| PQ | Product Quantization | 分组向量量化 |
| EMA | Exponential Moving Average | 发布的平滑权重 |
| GRU | Gated Recurrent Unit | 冻结特征下游分类头 |

## 为什么重要

| 项目 | 内容 |
|---|---|
| 机构 | 北京智源人工智能研究院（BAAI），BrainMU Team |
| 发布 | 2026-12-21 模型集合，官方推理库 0.1.0 |
| 原始资料 | 官网、GitHub、四个 HF 模型卡；完整技术报告尚待公布 |
| 许可证 | 源码和四个 model.safetensors 声明 Apache-2.0；示例和原始数据需分别遵守来源许可 |

八类模态是 EEG、iEEG、MEG、fNIRS、fMRI、spikes、calcium imaging、behavior/physiology；不是八个模型，也不是 16 种独立物理测量设备。**目前是 human、monkey、mouse 和 behavior 四个独立模型，同一架构而非一个跨物种共享参数检查点。** 每个模型组内共享八个 codebook，不同检查点的 ID 不能直接当作相同语义。这一分离方式对多传感器机器人表示设计有启发，但暂无机器人闭环验证。

## 核心机制

1. 输入先按设备的 SI 单位、采样率、时空网格与缺失观测掩码整理；连续信号降采样需抗混叠，spike/event 计数重分箱守恒。
2. 卷积前端将模态特定 patch 转为 1024 维，按 valid patch 选择 row-major 序列并加轴向 RoPE。24 层共享 encoder（16 头）提取特征。
3. 投影到 64 维并拆成 8 组各 8 维；每组在 4096 个单位向量中按余弦相似度选最近的 ID。单 patch 是八个 ID（[N,8]，不是八个 1024 维 token）。
4. 解码时用相应检查点 codebook 查表回 64 维，再经投影与独立 24 层 decoder 得到 [N,1024]，散布回网格，模态特定卷积头恢复信号。mask 和归一化元数据必备，不能由裸 ID 重建原始物理单位或时间轴。
5. 官网表述预训练为重建目标压缩。此次提供推理和另训下游头工具，未公开预训练全流程；完整 BrainMU 1.0 并未发布。

```mermaid
flowchart LR
  A["脑记录或行为序列"] --> B["设备专属预处理与观测掩码"]
  B --> C["CNN patch embedding"]
  C --> D["24 层 Transformer encoder"]
  D --> E["64 维向量分八组量化"]
  E --> F["每 patch 八个 ID 与位置"]
  F --> G["对应码本查表与 decoder"]
  G --> H["模态专属信号重建"]
  G --> I["冻结特征与单独训练任务头"]
```

### 实际接口

| 例示输入 | 支持速率 | 固定 canvas（不含组件轴） | patch |
|---|---|---|---|
| human EEG / iEEG | 128–1024 Hz | 256×3840 | 8×8 |
| human MEG / fNIRS | 300–1200 / 4–10 Hz | 384×2400 / 128×320 | 8×8 |
| human/monkey dynamic fMRI | 原生 TR | 2×96³ | 2×8³ |
| monkey/mouse spikes | 5–60 Hz | 1024×120 | 8×4 |
| monkey/mouse calcium | 1–30 Hz | 512×60 | 8×1 |
| mouse EEG | 128–1024 Hz | 1×5120 | 1×8 |
| behavior | 原始时钟 | 1×7680 | 1×8 |

完整 registry 共有 16 个 input key（含 static/dynamic fMRI），行为支持 178 个变量名，单窗只取一种变量。64 通道×1328 点的官方 EEG 例子有效 patch 数是 8×166=1328，满 canvas 是 32×480=15360，二者不能混淆。只有全部缺失 patch 才不进入序列；原始样本 mask 仍须保留。8 个 12 bit ID 理论 96 bit/patch，实际 int16 存档为 16 bytes/patch，未含 mask、位置、归一化和其他元数据，不能只用理论比特数宣称端到端压缩倍率。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 调用端
  participant L as loading.load
  participant P as prepare
  participant M as BrainTokenModel
  participant Q as Quantizer
  U->>L: 指定检查点与 device
  L->>L: 核验 config 和 SHA-256
  U->>P: 传入信号、采样率与单位
  P-->>U: Prepared 窗与掩码
  U->>M: encode
  M->>Q: 64 维特征
  Q-->>U: 八列离散 ID
  U->>M: from_ids 与解码请求
  M->>Q: 查表还原向量
  M-->>U: decoder features 或重建
```

## 评测与证据

项目方仍在系统评估，完整报告尚未公开。官网图表底层 [evaldata.js](https://brainmu.com/assets/evaldata.js) 实测 60 个 dataset×metric 条目，42 正、17 负、1 零（人 14/23、猴 15/20、鼠 13/17 为正）；这是混合指标与评估协议下的 gain 符号分布，不能当作 70% 数据集成功率、统一 SOTA 比例或绝对百分点。小鼠 IBL spike encoding gain=-0.3037，Allen Natural scenes gain=0.8164，反例与强项均存在。三项 Cogitate fMRI group map 原始/重建相关分别 0.986/0.987/0.852，不等于每个受试者相关；官网的模拟图示也不构成新真实数据。官方展示中，相同参与者睁眼/闭眼 EEG 的约 10 Hz alpha 峰在重建后仍然可见；示例分类划分保留 8 个参与者作测试。官网另称 IBL spike、Cogitate fMRI/iEEG 的三项既有分析对原始/重建记录使用相同下游分析，主要结论一致。此为项目方展示，不是独立复现；不能由重建相关性直接推出任务控制能力、临床有效性或因果脑机制。

官网 HumanCOIN 示例还报告两段短录音的结果不一致：32ch 工作台腕运动解码相关 r=0.475（带功率 -0.019），128ch 餐盘眼速带功率 r=0.652（BrainToken -0.528）；七目标校正 q=0.067。模型对动作的可预测性须分任务和参与者核验、控制肌电与眼动等混杂，不能外推为脑机实时控制。

## 工程实践

| 公开权重 | 模型卡总参数 | 实际 FP32 文件 |
|---|---:|---:|
| human | 784.7M | 3.139 GB |
| monkey | 783.4M | 3.134 GB |
| mouse | 717.2M | 2.869 GB |
| behavior | 650.3M | 2.601 GB |

四个仓 public、无需 gated 申请；HF 文件元数据合计 11.74 GB，源码内 SHA-256 与 LFS 摘要一致。官方 notebooks 在 H100 设置 12 GiB 分配上限，权重大小不代表推理峰值。单个检查点可选 CPU 或 CUDA；首次使用自动下载相应权重，不要盲目下载集合全部文件。

- 官方入口 `python examples/roundtrip.py human --output outputs/eeg.npz`；`bt.load("human")` 默认 CPU，`device="auto"` 可选择 CUDA。
- 检查 `bt.get_entry("human/eeg")`，长度、单位和 patch mask；保存 `checkpoint_sha256` 与 row order、rate、时间、mask、scale/offset。fMRI 返回标准化值，空间配准与重采样在模型前另做。
- `python -m braintoken.selftest human` 检查固定合成参考 ID，`--exact` 可要求完全一致。模型运行使用 FP32 且关闭 autocast/TF32；跨软硬件的近邻码可能有数值差异。
- 本次已核对 24 个 Python 源文件 AST 与固定 blob，一致；隔离原版预处理模块实测 16 输入定义、178 行为名、合成 EEG 单缺失 patch 后 1327 个有效 patch 和行为 80 点 mask，未装全模型依赖或下载权重，未执行自检/真实推理。
- 机器人研究可借鉴**传感器专属前端 → 兼容的 token 表示 → 单独读出头**的接口设计，实际部署仍需重新训练适配传感器并测延迟和任务成功率。

## 局限与风险

同一架构不证明跨物种共享语义；训练数据全集、tokenizer 预训练管线、正式基准统计及 BrainMU 1.0 权重待发布。模型卡与 HF 自动参数统计存在 2048 的差异，保留两种口径；未核实际权重二进制。对原始数据的使用及传播应核实来源许可，脑信号涉及隐私且不应将科研示例作医疗诊断。旧版 Brainμ0（2026-08）与此次四检查点分开看。

## 关联页面

- [统一多模态 Token](../methods/unified-multimodal-tokens.md)：不同传感器保持专属前端，共享表示接口。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：重建、冻结探针与外部泛化应分别验收。
- [Universal Brain Model](./paper-universal-brain-model.md)：Meta 五类人脑信号共享编码器；不同于 BrainToken 的跨物种分检查点产品量化，不是同协议排行榜。

## 参考来源

- [官方推理库固定版本及源码核对](../../sources/repos/braintoken.md)
- [项目页与发布边界归档](../../sources/sites/braintoken.md)
- [四个检查点模型卡与 LFS 摘要核对](../../sources/models/braintoken-1221.md)

## 推荐继续阅读

- [输入准备与传感器契约](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/docs/inputs.md)
- [Python API 与内存、精度、自检](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/docs/usage.md)
- [示例录音来源和独立许可](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/examples/data/README.md)
