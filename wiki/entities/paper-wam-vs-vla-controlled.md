---
type: entity
project_id: wam-vs-vla-controlled-comparison
arxiv: "2612.41454"
code: https://github.com/iPPLab/WAM-vs-VLA
weights: https://huggingface.co/ipplab/WAM-vs-VLA
tags: [paper, world-models, world-action-models, vla, robotics, flow-matching, benchmark]
status: complete
updated: 2026-12-26
original:
  - ../../sources/papers/wam_vs_vla_arxiv_2612_41454.md
sources:
  - ../../sources/papers/wam_vs_vla_arxiv_2612_41454.md
  - ../../sources/repos/wam-vs-vla.md
related:
  - ../concepts/world-action-models.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/generative-world-models.md
  - ./paper-fast-wam.md
  - ./paper-wamology.md
  - ./paper-pi05-open-world-vla.md
summary: "匹配638M动作expert设计、示范与训练schedule比较Wan W-WAM和Qwen Q-VLA。114任务62胜20平32负，三个基准aggregate胜；训练视频监督移除后6/6落后。视觉背景/低数据、动作专家和推理延迟可改变优势；Franka 78/100 vs72/100。JAX源码、10仿真BF16权重开放，无真机权重。"
---

# WAM Beats VLA：受控比较何时世界动作模型更好

[论文](https://arxiv.org/abs/2612.41454) · [代码](https://github.com/iPPLab/WAM-vs-VLA) · [模型权重](https://huggingface.co/ipplab/WAM-vs-VLA)

| 项目 | 信息 |
|---|---|
| 作者 | Ying Wu、Boxuan Dong、Heshuai Li、Xuanchen Liu、Yuanhao Guo、Junyi Hu、Weijia Wu、Zhenxiong Tan、Weihao Yu |
| 机构 | 北京大学、南方科技大学、新加坡国立大学 |
| 比较对象 | Q-VLA：Qwen3-VL-8B；W-WAM：Wan2.2-TI2V-5B 与冻结5.68B UMT5-XXL |
| 开放范围 | MIT 自有源码，46 training recipes，10 simulation BF16 exports；外部模型/数据条款独立；无真机权重及安全控制 |

## 一句话定义

使用匹配示范、优化流程、每观测视觉token数、30层638M动作专家设计，比较从视觉语言或视频生成预训练骨干学习控制，并消融训练未来视频损失与推理显式预测的独立收益。

## 英文缩写速查

| 缩写 | 全称 | 中文 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作 |
| WAM | World Action Model | 世界动作模型 |
| MoT | Mixture of Transformers | Transformer混合注意力 |
| VCT | Video Co-Training | 视频联合监督 |
| KV | Key/Value | 注意力键值 |

## 为什么重要

比较完整模型常混淆机器人预训练、专家、示范和架构；此研究控制其中多轴，检验视频预测监督能否在推理不生成未来帧时仍改善当前状态表示。两骨干参数、原始预训练、编码器并非相同，也不是控制FLOPs或严格等训练时间。

## 核心原理

- 共享专家**设计**，权重独立训练。30 blocks width1024/FFN4096，24 heads×128，32步动作块，10次 Euler；Qwen 8 KV头重复3次连接中间4–33层（F30 1–30/L30 7–36），Wan 30层逐层对齐。两者从各自基础权重出发，不做额外具身预训练；动作专家随机初始化、无直接text/state cross-attention，仍从backbone读取文本和本体状态。
- Standard W-WAM 使用独立噪声与时刻的动作和未来视频flow matching，两损失分别reduce再等权。当前video latent干净，未来损失不含首帧。当前video query不读未来/动作，未来视频可读当前及未来但不读动作，动作只能读当前帧与动作。推理prefill当前帧KV，10次仅去噪动作；w/o VCT置video loss0，推理不变；Joint让动作访问未来latent，必须同步去噪未来和动作，无法使用相同的单帧缓存。
- Q-VLA图像token、instruction、projected state token形成prefix。Action loss反传到连接范围之前的层，最后连接层仅K/V参与梯度。Qwen与Wan位置编码不同、非同一网络。
- 数据比例实验RoboCasa trajectory presentations 名义固定，实际更新48,620–52,448；LIBERO固定epoch、追加视觉多样性并改总更新数，实际数据倍率1.28/1.56/2.19而非标称1.25/1.5/2。

```mermaid
flowchart LR
    A["当前观测、语言、本体"] --> Q["Qwen VLM prefix"]
    A --> W["Wan 当前视频 latent"]
    Q --> E["Q-VLA 独立 638M 专家"]
    W --> F["W-WAM 独立 638M 专家"]
    T["未来视频，仅训练"] --> V["Video flow loss"]
    W --> V
    V --> W
    E --> B["动作 flow loss"]
    F --> B
    E --> C["推理 32动作"]
    F --> C
```

## WAM 与 VLA 的受控评测对比

| 作者报告 | W-WAM | Q-VLA | 说明 |
|---|---:|---:|---|
| LIBERO | 97.30% | 96.25% | 2000试验；40任务16胜12平12负，长期任务差距为主 |
| RoboTwin | 91.91% | 89.06% | 10000试验 |
| RoboCasa | 60.25% | 57.25% | 1200试验，未见物体 |
| LIBERO-Plus | 71.05% | 64.62% | 原LIBERO权重，10030变体 |
| LIBERO-Pro | 43.55% | 34.47% | 原LIBERO权重，10000试验 |
| 真机Franka标准 | 78/100 | 72/100 | 四任务各25；各赢2任务，外部π0.5 93/100 |
| 真机干扰 | 48/120 | 32/120 | 外部π0.5 82/120；拾取88/120 vs68/120 |

114标准任务62胜20平32负；Plus原数据language 88.87 vs44.70%，背景39.41 vs79.37%；去语言另外6类Q-VLA反领先34成功。2×增加示范后背景98.23 vs87.73%，整体87.79 vs75.25%。RoboCasa人类-only对最优L30 49.33 vs51.08%，2×→4×数据同等近似预算，W-WAM60.25→64.92%，Q-VLA57.25→51.50%；5× W66.75 vs L30 55.58%。原π0.5具身预训练不匹配，仅外部参照，不能拿受控胜率宣称超越全部VLA。

| LIBERO-Plus 追加24轨迹/任务 | 成功率 | 5090均值/32动作 | 采样峰值显存 |
|---|---:|---:|---:|
| W-WAM w/o VCT | 73.04% | 83.11ms | 23.61GiB |
| Q-VLA | 75.07% | 67.57ms | 18.54GiB |
| W-WAM Standard | 87.17% | 83.25ms | 23.61GiB |
| W-WAM Joint | 90.31% | 399.91ms | 23.81GiB |

去视频监督6/6落后Q-VLA，恢复+10.65–16pp；Joint额外+0.5–4.67pp，5090此条件4.8倍延迟。真机同步阻塞：仅执行首16步@30Hz再推理，成功试验均值Q63.64/W80.06ms，仅计warm后推理不含网络/queue；完成时间还受动作请求数影响，不等于固定控制Hz。无置信区间独立复现，timing只对各自成功试验。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as compare predict or serve
    participant P as W-WAM policy
    participant V as Wan VAE and UMT5
    participant K as Video KV cache
    participant A as Action expert
    C->>P: canvas, state, instruction
    P->>V: encode current frame and text
    V-->>P: latent and context
    P->>K: prefill single latent frame
    loop 10 Euler steps
        P->>A: noise action, time, cached KV
        A-->>P: velocity
        P->>P: Euler update
    end
    P-->>C: unnormalized action chunk
```

## 工程实践

JAX源码实际检查MoT mask、flow loss、shared ActionBlock、single-frame prefill 与Joint分支。两个公开infer closure均在构造时生成一次初始噪声（配置noise_seed），复用而非每次请求重抽；计时text_cache disabled。提取原 mask、copy-length、data selection函数，以NumPy代替jnp.asarray做7/7合成CPU合同检查（Standard/Joint遮挡、copy隔离、非法长度、确定性嵌套episode池）；非JAX模型推理。HF10项checkpoint manifest及目录存在性核验，单个W-WAM LIBERO约8.80GB加共享VAE/T5约12.8GB，Q-VLA LIBERO约13.77GB；不可宣称RTX3070 8GB直接复现。训练与推理配置、图像顺序、归一化、数据split需一致。

## 局限与风险

未来预测在训练有用不证明未来显式生成是必要条件；背景/语言扰动不同，训练额外来源与时长影响结果；动作专家共享设计而非同权重，Qwen/Wan native预训练及架构不同；RoboTwin F30/L30使用4×256 microbatch而主模型一次1024，数值随机流不同。单一真机平台四任务，无真实机器人权重、示范、运行安全层；不把模拟policy直接部署。

## 结论

工程上先用匹配训练数据及可控动作接口比较Standard WAM与VLA，针对背景和语言分别做压力测试；显式Joint仅在增益覆盖额外延迟且满足闭环要求时考虑。公开实验支持在已测设定视频监督改善控制，不是所有WAM普适胜VLA。

## 参考来源

- [原文与附录](../../sources/papers/wam_vs_vla_arxiv_2612_41454.md)
- [代码与权重归档](../../sources/repos/wam-vs-vla.md)

## 关联页面

- [World Action Models](../concepts/world-action-models.md)
- [具身评测](../methods/embodied-agent-benchmarking.md)
- 对照标准任务、分布偏移和真机扰动时，分别对齐任务判据和试验条件。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [Fast-WAM](./paper-fast-wam.md)
- [WAMology](./paper-wamology.md)
- [π0.5](./paper-pi05-open-world-vla.md)
- [WAM路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [实验配置](https://github.com/iPPLab/WAM-vs-VLA/blob/main/docs/experiments.md)
- [模型下载指南](https://github.com/iPPLab/WAM-vs-VLA/blob/main/docs/checkpoints.md)
