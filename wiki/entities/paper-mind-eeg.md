---
type: entity
project_id: mind-eeg
arxiv: "2612.24072"
project: https://mind.eeg.fm/
code: https://github.com/OrangeP0P/mind-eeg
weights: https://huggingface.co/OrangeJuicy/mind-eeg
status: complete
updated: 2026-12-29
tags: [paper, polyu, eeg, bci, foundation-model, representation-learning]
summary: "MIND-EEG 将单极/双极电极位置与物理时序编码到EEG块，预训练798,943小时353数据集，其中93.07%为受控临床集；模型18–108M变体及权重已公开，完整语料和训练未开放。"
original:
  - ../../sources/papers/mind-eeg-arxiv-2612-24072.md
sources:
  - ../../sources/papers/mind-eeg-arxiv-2612-24072.md
  - ../../sources/repos/mind-eeg.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/unified-multimodal-tokens.md
  - ../methods/robot-learning-data-pipelines.md
  - ./paper-eeg-arena.md
  - ./paper-omnieeg-bench.md
  - ./paper-universal-brain-model.md
---

# MIND-EEG：大规模异构脑电基础模型

## 一句话定义

先统一电极拓扑几何与以秒为单位的时间，再对遮住的 EEG 波形块进行重建预训练，让相同编码器适配不同电极布局和受试者的下游任务。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EEG | Electroencephalography | 脑电 |
| FM | Foundation Model | 基础模型 |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| MAE | Mean Absolute Error | 训练重建损失 |
| FFT | Full Fine-Tuning | 全量微调 |
| LP | Linear Probing | 冻结主干线性探针 |
| SST | Scratch Supervised Training | 相同结构随机初始化监督训练 |

## 为什么重要

机构：香港理工大学（PolyU）、利物浦大学、西交利物浦大学。改变脑电电极数量/位置及双极差分方式会影响物理信号含义。MIND-EEG 直接编码有序电极位置，不只按 channel index 编码；在人机协同/辅助设备中适合作为意图解码候选表示，并非已经训练好的机器人动作控制器。

## 核心原理与流程总览

```mermaid
flowchart LR
  A["EEG 200Hz 波形"] --> B["各通道200点块"]
  C["有序电极端点及区域"] --> D["共享球面和23D拓扑描述"]
  B --> E["波形线性投影"]
  D --> F["拓扑 MLP"]
  E --> G["时空 token 相加"]
  F --> G
  G --> H["块 mask 与物理时间 RoPE"]
  H --> I["Transformer 编码可见 token"]
  I --> J["恢复网格和解码器重建"]
  I --> K["下游池化或 token 读取"]
  K --> L["任务分类头"]
```

1. 电极系用最小二乘拟合头心，径向投影到0.095m参考球。单电极记录仅有效端点A；双极记录保留有序A、B和信号A−B。
2. 23维拓扑描述 = 3D中心、3D有向跨度、1个双极标记、8维脑区覆盖和8维方向差分。F3/F4/C3/C4/T7/T8/P3/P4区域锚点球面距离 softmax 权重。参考球不等于个体解剖脑源定位。
3. 波形块共享线性投影，与拓扑 MLP 结果加和；按块实际起始秒数旋转 attention Q/K。随机遮块，visible encoder 后恢复零填充遮盖 token、再加拓扑进入 decoder，masked 平均绝对误差；训练对端点加入小高斯扰动。
4. 18M/39M/69M/108M（tiny/small/base/large），hidden 384/384/512/640、head 6/6/8/10、depth10/22/22/22。

## 数据与实验评测

| 项目 | 论文口径 |
|---|---|
| 预训练 | 353数据集798,943.36小时；4,939预训练文件、70,961受试者计数、218,828 sessions；全部200Hz |
| 受控临床子集 | 743,602.60小时、36,087受试者、86,721 sessions，约93.07%总时长，不能认为全800k h均公开 |
| 计算量 | H20 96GB、batch850；18M tiny 4,023、108M large 8,143 H20 GPU-hours（表8） |
| 主评测 | 20数据集共26任务，6个星号配置仅用于规模/消融；主表跨人18任务、同人19任务，与20数据集总覆盖不可混用 |
| 跨受试者 | 23/36设置最好；base FFT 71.9%、large LP 61.4%（完整18数据集口径） |
| 同受试者 | 20/38最好或并列，large FFT81.2%、LP64.7%（作者报告） |

模型规模实验（图3/表5）在另一16任务条件下，18M→108M FFT 66.49→71.63%（+5.14百分点），LP 53.40→60.43%。同架构 SST 基本不变；预训练63/64设置提高。数据规模实验 tiny 56,524.6→798,943.36小时，表6跨人 BA60.91→64.41%（+3.50百分点），16任务三指标48项中42提高。8任务消融：去拓扑平均降8.27百分点，去物理时间降2.38百分点；去掉拓扑后 OpenBMI BA降31.04百分点。增益是受这些任务、数据组成及算力条件约束的作者报告，非生物诊断或实时 BCI 数据。

## 与其他工作的对比

- [EEG-Arena](./paper-eeg-arena.md) 的跨模型观察无一致参数规模效果；MIND 同家族数据和模型规模实验更接近控制变量。
- [OmniEEG-Bench](./paper-omnieeg-bench.md) 观察数据集覆盖与名次关联；这里大多数小时来自单个受控临床源，规模和多样性不是一回事。
- [Universal Brain Model](./paper-universal-brain-model.md) 统一多种不同脑记录输入前端，而 MIND 是 EEG 专用跨通道表征；并非等价输入/输出或同评测口径。

## 结论

电极拓扑、物理时间和大量预训练对 EEG 表征有贡献，仍须以目标设备、受试者和任务的实际验证来判断下游用途。

- 模型大小固定时有数据规模增益，但必须披露受控语料占比与目标数据隔离。
- 参数规模增加在该训练设置改善 FFT/LP，不能直接外推到其他家族。
- 读取公开编码器后还需任务头、设备校准、时间延迟及拒识指标。
- 核对 MIT 代码与 CC BY-NC 4.0 权重，避免以“开源”推断商用许可。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant I as examples/inference.py
  participant M as MIND
  participant S as safetensors.safe_open
  participant G as resolve_geometry
  participant E as MINDEncoder
  I->>M: from_pretrained checkpoint variant
  M->>S: strict 加载 encoder 和 query
  I->>M: EEG 和同序电极名
  M->>G: 解析有序端点与脑区几何
  M->>E: tokenize 和物理时序
  E-->>M: channel-major patch token
  M-->>I: 查询池化或原始 token
```

## 工程实践

[官方代码](https://github.com/OrangeP0P/mind-eeg/tree/6b254e079d84ee8bebc7ff1bfe29fd0caaf289e7) 与 [权重](https://huggingface.co/OrangeJuicy/mind-eeg/tree/dc02c9be036120c66f0bcf046879004fa4ec4b32) 已发布，非 gated；四完整预训练 safetensors 127.1/211.9/333.7/494.8MB（含 encoder、pooling query、decoder 和 mask token，不是显存实测）。代码 MIT、权重 CC BY-NC 4.0。standalone `from_pretrained` CPU 只装 encoder/query，200Hz float32 [B,C,T] 与同序有效电极名；不重叠1秒完整块且余数丢弃，未知电极报错。base 示例 [1,3,800]→tokens [1,12,512]、pool [1,512]；非机器人命令。下游 EEG-Arena 配套 configs/mind-eeg 4份 JSON；选13个标准化任务 cache 约43GB，其他从原始数据处理。没有完整受控预训练语料和可执行预训练管线；本次静态审阅代码、未下载大权重或实测，模型大小不能证明 RTX3070 8GB可用。

## 局限与风险

主要语料为受控临床记录，数据组成及跨来源重复受试者未完全核实；容量、训练计算量共同变化，未探索更大模型。项目动态榜单含其他脑模型并对部分预训练重叠另作标记，和论文主榜口径不同。离线分类不能当作临床诊断、安全在线 BCI 或通用机器人控制证明。

## 关联页面

- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [统一多模态 Token](../methods/unified-multimodal-tokens.md)
- [机器人数据工程](../methods/robot-learning-data-pipelines.md)
- [EEG-Arena](./paper-eeg-arena.md)
- [OmniEEG-Bench](./paper-omnieeg-bench.md)
- [Universal Brain Model](./paper-universal-brain-model.md)

## 参考来源

- [48页论文与数据表核读](../../sources/papers/mind-eeg-arxiv-2612-24072.md)
- [官方源码与公开权重核对](../../sources/repos/mind-eeg.md)

## 推荐继续阅读

- [原文](https://arxiv.org/pdf/2612.24072v1) · [项目主页](https://mind.eeg.fm/)
