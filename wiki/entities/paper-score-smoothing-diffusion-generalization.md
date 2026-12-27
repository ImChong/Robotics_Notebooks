---
type: entity
project_id: score-smoothing-diffusion-generalization
arxiv: "2601.19285"
code: https://github.com/XinyuZhou2001/smoothing_the_score
tags: [paper, diffusion, generative-model, generalization, uw-madison]
venue: "arXiv 2026 (cs.LG)"
status: complete
updated: 2026-12-26
summary: "通过无噪声条件和近邻温度平滑抑制经验 score 中的单训练样本主导效应，提升局部流形探索；图像实验显示记忆减少，但过度平滑与源码未完整发布仍是边界。"
original:
  - ../../sources/papers/score_smoothing_arxiv_2601_19285.md
  - ../../sources/repos/smoothing-the-score.md
sources:
  - ../../sources/papers/score_smoothing_arxiv_2601_19285.md
  - ../../sources/repos/smoothing-the-score.md
related:
  - ../methods/diffusion-motion-generation.md
  - ../concepts/diffusion-model.md
  - ../methods/diffusion-policy.md
  - ../formalizations/probability-flow.md
---

# Smoothing the Score Function to Enhance Generalization in Diffusion Models · 平滑 Score 改善扩散泛化

## 一句话定义

把原本由最邻近训练样本主导的扩散 score 改成由局部多个样本共同影响的平滑向量场，减轻生成模型复制训练样本的倾向。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DSM | Denoising Score Matching | 通过加噪与已知噪声分量监督 score |
| ESM | Explicit Score Matching | 显式拟合真实分布的 score |
| VE-SDE | Variance Exploding Stochastic Differential Equation | 噪声方差随时间增大的扩散过程 |
| KNN | K-Nearest Neighbors | 搜索近邻中心 |
| FID | Fréchet Inception Distance | 生成与真实图像特征分布距离 |
| NFE | Number of Function Evaluations | 采样函数调用次数 |

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 威斯康星大学麦迪逊分校（University of Wisconsin–Madison） |
| 作者 | Xinyu Zhou、Jiawei Zhang、Stephen J. Wright |
| 原始论文 | [arXiv:2601.19285v3](https://arxiv.org/abs/2601.19285v3)，2026-01-27 初稿、2026-09-10 v3（61 页） |
| 核心方法 | Noise Unconditioning + Temperature Smoothing |
| 实现 | [GitHub](https://github.com/XinyuZhou2001/smoothing_the_score)，MIT；缺模型目录和权重，入口无法独立完整运行 |

## 为什么重要

理论上精确学习有限数据集的经验 score 会将逆扩散拉回训练分布；但实际神经网络可生成新样本。作者从高维高斯壳重叠与 softmax 权重支配出发解释这种差别。对机器人 Diffusion Policy 的启发是：低噪声精确拟合示教轨迹不一定最利于留出场景的泛化；但操作策略需独立验证动力学、接触及闭环成功率，本论文未做这些实验。

## 核心原理与流程总览

设训练样本中心为 μ_j，在固定噪声尺度 σ 的经验混合密度中，score 是各分量 score 的加权和。权重为对应高斯密度的归一化值，随着 σ 变小，距离的微小差异也会造成权重极不均衡。最近两个中心权重切换会让相邻采样点的更新方向发生跃迁。

- **无噪声条件（Noise Unconditioning）**：移除网络显式 σ 输入，仍从 log-uniform 噪声尺度采样扰动并使用 σ² 加权 DSM。所得目标是所有训练中心与所有噪声尺度组成的统一高斯混合。采样可以看作固定 log-density 的梯度上升，而非依赖时间的不同目标。作者的最优壳尺度约为 ||x−μ_j||/√(d−2)，每个中心独立确定。
- **温度平滑（Temperature Smoothing）**：在 σ≤σ_collapse 时引入 KNN 近似，把中心的最优壳 log-weight 除以 T，再加权分量 score。主实验采用 T_i=max(σ_collapse/σ_i,1)。高温减弱单中心支配，过高会让样本偏离局部流形。新的 score 是平滑代理，不是原混合 score 的严格无偏估计。
- **使用特征空间找近邻**：用预训练 ResNet-18 把图像变为 512 维特征选择 KNN，然后回到像素空间计算 score 目标；不是在 latent diffusion 中训练或采样。

```mermaid
flowchart TD
  A["训练图像中心"] --> B["抽样噪声尺度并扰动"]
  B --> C["无噪声条件 score 网络"]
  B --> D{"噪声尺度是否低于阈值"}
  D -->|否| E["单样本 DSM 目标"]
  D -->|是| F["像素或特征空间 KNN"]
  F --> G["逐中心最优壳和温度权重"]
  G --> H["近邻分量 score 加权目标"]
  E --> I["匹配网络预测"]
  H --> I
  C --> I
  I --> J["训练后的 score 场"]
  J --> K["采样并评估记忆与质量"]
```

## 实验评测与平滑方法对比

论文采用 NCSN++ / VE-SDE 同架构对照、AdamW 2e-4、seed 42，在 4×L40S 和 2×H200 上训练。下列为作者报告，不是本次复现：

| 数据 / 条件 | Conditioning | Unconditioning | Temperature |
|---|---:|---:|---:|
| Cat-Caracal 1200 训练图，每法生成1000张，像素 d1/d2<2/3 标记记忆数 | 128 | 92 | 11（T=1/σ,K30）；4（K100 或 T=7/σ,K10） |
| CIFAR-10 100k 生成，二阶段筛选+人工核验，全量记忆对 | 514（正文）/512（图注） | 447 | 530（K10）、426（K30，T=1/σ） |
| CIFAR-10 上一行剔除三类重复车图 | 324 | 264 | 238（K10）、172（K30） |
| CIFAR-10 SDE PC 1K NFE，train/test FID ↓ | 6.49/6.56 | 7.33/7.34 | 7.96/7.98（T=7/σ,K100, feature；pixel 50.81/51.08） |
| CelebA 64² SDE PC 1K NFE，train/test FID ↓ | 7.25/7.81 | 7.07/7.34 | 8.40/8.19（T=10/σ,K100, feature；pixel 61.97/60.91） |

附录谱分析用 200 个 CIFAR-10 中心与 1000 个相邻竞争区域的采样点、共同温度及步长 η=0.001：平均线性扩张率由 27.7656（T=1）到 0.9853（T≥10⁵），在 T=700–800 左右从平均扩张转为平均收缩。不是通用温度推荐值或全局稳定性证明。

训练成本（两张 L40S，前1000 batch）：CIFAR-10 feature KNN T=5/σ K30 为 0.3540 秒/batch、16.86 GB，基线 0.3551 秒、16.22 GB。CelebA pixel KNN 0.5066 秒而 feature 0.4168 秒，基线 0.4115 秒。高分辨率 ImageNet 64² 与 CelebA-HQ 256² 仅定性展示。

## 结论

平滑 score 可以降低所测记忆现象，但泛化与保真度要一起验收。

- Cat-Caracal 的 128→4 是特定像素近邻判定，而非对任意数据的记忆率保证。
- CIFAR-10 的未去重全量对中 K10 反而增加；重复样本仍需数据去重，不可能依靠温度单独解决。
- 温度与 K 都是几何邻域的超参，过度平滑导致 FID 大幅恶化；特征近邻缓解但不保证正确语义融合。
- 在机器人策略中应分别测去重示教、留出物体/起始位姿、动作物理可行性与真机成功率，不能用 FID 代替闭环评估。
- 无噪声条件并不等价于任意 sampler 都可直接替换；步长须与有效噪声一致，尤其 ODE 末期。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as "Code/main.py"
  participant R as "run_lib.train"
  participant D as "datasets / 98 batch 近邻池"
  participant L as "losses.get_smld_loss_fn"
  participant M as "models（当前快照缺失）"
  E->>R: mode=train, config, workdir
  R->>M: create_model
  Note over M: 缺失 models 包，公开快照无法完成此入口
  R->>D: 数据迭代器和近邻池
  R->>L: get_step_fn
  L->>L: 预计算特征，抽样噪声
  L->>M: model_fn(perturbed_data, labels)
  alt 默认 k=1、threshold=0
    L->>L: 仅单样本 DSM
  else 启用低噪声分支（需改配置/实现）
    L->>D: KNN 索引与中心
    L->>L: compute_explicit_score
  end
  L-->>R: loss / backward / optimizer / EMA
```

图基于固定 Git commit 中真实入口及静态调用路径，缺失依赖之后的交互为源码可读意图，不表示成功运行。代码中的低噪声分支默认关闭；代理计算温度为 √d、各分量采用当前 scheduled σ²，与论文的逐中心最优噪声、σ_collapse/σ 设置有差别。源码公开但不等于可直接复现全实验。

## 工程实践

先复查仓库完整性和训练入口，明确去掉的是噪声嵌入还是仍由内部标签缩放 score。低成本数学 sanity check：logit 差为 6 的二中心 softmax，T=1、10、100 时最大权重为 0.99753、0.64566、0.51500（本次独立核算）。仅说明权重被软化，不是模型训练结果。

建议用固定随机种子、数据划分与网络规模构造 conditioning、unconditioning、temperature 三组；先做重复示教去重的对照，再在留出物体及初始位姿上观察成功率、动作分布、最近邻比例与安全失败。每组固定采样 NFE 或实测推理时间、明确同步或异步控制循环。若出现接触任务多模态相互抵消，降低 K 或温度并单独评估不同任务条件，而不是把动作平均成不可执行的轨迹。这是对论文思路的工程迁移建议，并非作者验证。

## 局限与风险

- 理论中的局部谱界依赖固定最优壳、同温度和近邻噪声比等假设；常温与尺度相关温度不应直接混成同一严格结论。SDE 自校正推导涉及期望平方残差，不是逐样本安全保证。
- ODE 日程与实际噪声不匹配可能导致超调；论文用最近训练中心距离估算有效 σ，公开 PC/ODE 入口未核实相同实现。10/50/100 NFE 图像仅是作者定性图片，不是普遍时延收益。
- 当前固定源码 26 个文件、19 个 Python AST 通过；缺模型定义、权重、配套说明，GitHub 无 Release。CIFAR 配置训练步数/EMA、CelebA batch、PC 返回 NFE 等和论文不完全一致；没有运行实训。
- 去除噪声条件不同于去除任务/观测条件；全文没有报告机器人 Diffusion Policy 的性能或真机数据。

## 关联页面

- [扩散动作生成](../methods/diffusion-motion-generation.md) — 对照连续轨迹生成的局部平滑与物理可行性，不把图像泛化直接等同于动作质量。

- [Diffusion Model](../concepts/diffusion-model.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [Probability Flow](../formalizations/probability-flow.md)
- [机器人扩散/DiT/Flow 纵深路线](../../roadmap/depth-robotics-diffusion-dit-flow.md)

## 参考来源

- [原文核读及实验表](../../sources/papers/score_smoothing_arxiv_2601_19285.md)
- [代码版本与复现差异](../../sources/repos/smoothing-the-score.md)

## 推荐继续阅读

- [论文 v3 HTML（含 A–C 附录）](https://arxiv.org/html/2601.19285v3)
- [Score-based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456)
