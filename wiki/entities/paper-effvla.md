---
type: entity
arxiv: "2609.13984"
tags: [paper, vla, efficient-policy, libero, li-auto, casia, ucas, bupt, ucl, edinburgh]
status: complete
updated: 2027-01-02
code: https://github.com/mindvla-team/EFFVLA
related:
  - ../methods/vla.md
  - ../methods/pi0-policy.md
  - ./paper-minerva-libero.md
  - ./paper-openvla.md
  - ../overview/embodied-resources-10-papers-technology-map.md
original:
  - ../../sources/papers/next-inbound-health-20261212-205.md
sources:
  - ../../sources/papers/next-inbound-health-20261212-205.md
  - ../../sources/papers/effvla_2026.md
  - ../../sources/sites/effvla-mindvla-github-io.md
  - ../../sources/repos/mindvla-effvla.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md
summary: "EffVLA（MindVLA / 理想等，2026）：固定 SigLIP2+Qwen2.5 扫 action-head 四轴；VLM-init 对齐单杠杆 +7.1 点零延迟；~3.75B 效率膝；LIBERO-Plus 六轴领先；mindvla-team/EFFVLA 部分开源。"
authors:
  - "Luoyang Sun"
  - "Guoyang Xia"
  - "Fengfa Li"
  - "Lei Ren"
  - "Xinyu Cui"
  - "Haifeng Zhang"
  - "Fangxiang Feng"
  - "Kaike Zhang"
  - "Kun Zhan"
  - "Yan Xie"
  - "Jun Wang"
  - "Cheng Deng"
---

# EffVLA：什么决定高效 VLA 的 action head

**EffVLA**（*What Makes an Efficient VLA? Navigating Action-Head Design, Scaling, and Latency*，[项目页](https://mindvla-team.github.io/EFFVLA/)，[代码](https://github.com/mindvla-team/EFFVLA)）由 **中科院自动化所 / 国科大 / 理想汽车 / 北邮 / UCL / 爱丁堡** 等联合开展：在 **固定骨干**（SigLIP2-So400m + Qwen2.5）与 **固定管线**（DROID → LIBERO / LIBERO-Plus）下，对 action head 的 **decoder / loss / init / inference passes** 与 **V/L/A 模块尺度** 做 **延迟配对** 的 factorial 设计空间研究。

> 署名核对（2027-01-02）：[arXiv:2609.13984v2 作者元数据](https://arxiv.org/abs/2609.13984v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**VLA 效率的第一杠杆是把 action head 与语言骨干对齐（VLM-init），而不是先堆 flow matching 或多 pass 解码。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| EffVLA | Efficient VLA | 本文提出的紧凑 VLA 配方 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| VLM | Vision-Language Model | 本文从 Qwen2.5 末层拷贝初始化 head |
| KV-share | Key-Value sharing | head 读骨干的共享 KV 接口 |
| LIBERO-Plus | LIBERO perturbation suite | 七轴零样本扰动评测 |

## 为什么重要

- 用户指定 ingest 的核心论文；纳入 [十篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md) 的 **VLA 设计空间** 支线。
- 在 **测得 on-device 延迟** 下重排 OFT / π₀ / FAST 等常见 head 选择。
- **部分开源** action-head 建模代码，可接入 starVLA 类框架。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 中科院自动化所；国科大；长三角 AI Lab；理想汽车；北邮；UCL；爱丁堡 |
| **骨干** | SigLIP2-So400m + Qwen2.5-3B |
| **Headline 配方** | 4 层 TF block head，**VLM-init**，单 pass **L1** |
| **规模** | ~**3.75B** 总参（head ~0.35B）；chunk 延迟 **39.2 ms**（RTX 5090, bf16, bs=1） |
| **开源** | **部分开源**：`mindvla-team/EFFVLA`（action-head 模块）；arXiv 截至入库日待挂 |

## 流程总览

```mermaid
flowchart TB
  subgraph backbone ["固定 V+L 骨干"]
    V[SigLIP2] --> KV[KV-share 接口]
    L[Qwen2.5] --> KV
  end
  KV --> head[Action Head 四轴扫掠]
  head --> act[动作 chunk]
  subgraph axes ["正交轴"]
    d[Decoder]
    loss[Loss]
    init[Init: random vs VLM-init]
    pass[Passes: 1 vs 4]
  end
  axes -.-> head
```

## 三大发现（项目页）

1. **对齐优先**：从语言骨干拷贝末层初始化 head → **+7.1** LIBERO-Plus 点、**零延迟成本**；对齐后 flow matching **−4.4**，额外 pass 落入噪声。
2. **容量回报在对齐之后**：对齐 head 每 +1 ms 约 **+4** 成功率点；未对齐仅约 **+1.3**。
3. ** modest 规模膝**：任一模块超过 `l` 配置准确率平台、延迟仍升；~3.75B 接近 π 系常用尺度。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 维护者
  participant GH as mindvla-team/EFFVLA
  participant VLA as starVLA / 自有 VLA 栈
  participant B as SigLIP2+Qwen2.5 骨干
  U->>GH: clone action-head 模块
  U->>VLA: 接入 EffVLA / Pi0 head 实现
  VLA->>B: KV-share 读骨干
  B-->>VLA: 多模态上下文
  VLA->>VLA: VLM-init 4-layer TF + L1 单 pass
  VLA-->>U: LIBERO / 真机 SO-ARM101 chunk
```

## 实验与评测

- **LIBERO 标准四 suite**：EffVLA **98.2%** 平均，与 ABot-M0 等顶行同 band（96–99%）。
- **LIBERO-Plus 七扰动轴**：**六轴列最佳**；camera **+7.9** vs ABot-M0；Init **+37.9** vs OpenVLA-OFT；仅 sensor noise 落后（与 MLP head 消融一致）。
- **真机 SO-ARM101**：配方不变，五语言分拣任务 **40/50**（多物体指令成功率递减）。

## 与其他工作对比

> 下表只做 **定位对照**：EffVLA 的贡献是「固定骨干 + 固定管线 + 延迟配对」的 **设计空间扫掠**，与下列各页多数不共享同一训练数据与评测协议，成功率不可直接横比（跨基准横比的误读见 [评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) ③ 层）。

| 对照 | 差异读法 |
|------|----------|
| [OpenVLA / OpenVLA-OFT](paper-openvla.md) | 同为 LIBERO 系 head 设计的参照系，但优化轴相反：OFT 主要在 **解码形态**（并行解码、连续动作、L1 回归）上做加法；EffVLA 的结论是这些表达力技巧属 **补偿项**，在 head 与语言骨干对齐后收益缩水，而 Init 轴上 EffVLA 领先 OFT **+37.9** |
| [StarVLA](../methods/star-vla.md) | 同持「强 VLM 底座 + 轻 head 足够」的极简主张；EffVLA 把它从经验口号做成 **可测量的单杠杆**——VLM-init 带来 **+7.1** 点且 **零延迟成本**，并给出 CKA 0.76 vs 0.24 的对齐度证据 |
| [π₀ / π₀.₇ 系](../methods/pi07-policy.md) | π 系代表 **flow matching 动作头** 一支；EffVLA 的消融显示对齐之后 flow matching 反而 **−4.4**，即「先买表达力」在延迟配对下不划算。注意二者训练数据规模差一个量级，本条只读 head 形态的取舍 |
| [MINERVA](./paper-minerva-libero.md) | 同为「LIBERO 上做极小参数量」的效率工作，但砍的位置不同：MINERVA 砍到 0.54M **task-ID 策略**（不带语言泛化），EffVLA 保留完整 V+L 骨干、把膝点定在 ~**3.75B**。MINERVA 报 CPU 5.1 ms/chunk，EffVLA 报 RTX 5090 39.2 ms/chunk，**硬件不同不可横比** |
| [LIBERO / LIBERO-Plus](./libero-benchmark.md) | 评测底座本身：EffVLA 的主证据落在 **LIBERO-Plus 七扰动轴**（六轴列最佳）而非标准四 suite（98.2%，已与顶行同 band 饱和）——读这类结果要先看是标准榜还是扰动榜 |
| [VLA SOTA Leaderboard](./vla-sota-leaderboard.md) | 桌面 VLA 相对位次的索引入口；本页数字来自项目页，未与该榜逐条核对同协议，不要把两处成功率并排成一张表 |

## 结论

**EffVLA 把 VLA 效率问题收成「先对齐 head，再 modest 扩容量，别在未对齐时买 flow/多 pass」。**

1. **VLM-init 是单轴最大杠杆** — 且在每个模块尺度都成立。
2. **表达力技巧是补偿项** — flow / 多 pass / 更重 decoder 只在 random init 时划算。
3. **对齐可测量** — CKA 0.76 vs 0.24；指令注意力质量差异可复现。
4. **~3.75B 是实测膝** — 再大主要加延迟。
5. **开源边界** — 代码聚焦 action-head；全栈训练权重需跟进 arXiv/官方发布。

## 工程实践

| 项 | 建议 |
|----|------|
| 何时引用 | VLA head 设计、延迟配对 ablation、LIBERO-Plus 鲁棒性 |
| 复现 | 先接 `EFFVLA` 模块 + 自有 DROID→LIBERO 管线；核对 VLM-init 拷贝层 |
| 开源 | **部分开源**（action-head）；全权重 **待 arXiv** |

## 局限与风险

- 因果性：对齐仅通过初始化操纵；permuted-layer 对照列为 future work。
- SimplerEnv 样本量小（~96 trials/模型），标准误约 7 点。
- 真机仅 feasibility，未在同一硬件上对比全部 substrate。

### 原文核对：证据与适用边界

同 L1 头初始化对照，LIBERO-Plus 从 72.7% 到 79.8%，实测推理 39.3 ms 与 39.2 ms；不是用更大的视觉模型换出来的收益。

其中一些横向对比同时更换读出接口或模块结构；注意力观测不证明因果。

## 关联页面

- [VLA](../methods/vla.md)
- [π₀](../methods/pi0-policy.md)
- [MINERVA](./paper-minerva-libero.md)
- [十篇资源技术地图](../overview/embodied-resources-10-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next-inbound-health-20261212-205.md)

- [EffVLA 论文/项目摘录](../../sources/papers/effvla_2026.md)
- [EffVLA 项目页归档](../../sources/sites/effvla-mindvla-github-io.md)
- [EFFVLA 仓库归档](../../sources/repos/mindvla-effvla.md)
- [具身智能小站 2026-09-15 盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md)

## 推荐继续阅读

- 项目页：<https://mindvla-team.github.io/EFFVLA/>
- 代码：<https://github.com/mindvla-team/EFFVLA>
