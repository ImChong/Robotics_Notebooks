---
type: entity
project_id: rynnworld-latent
tags:
- paper
- world-model
- latent-action
- cross-embodiment
- digital-teleoperation
- alibaba
- damo-academy
status: complete
updated: 2027-01-02
arxiv: '2610.36791'
venue: arXiv 2026
project: https://alibaba-damo-academy.github.io/RynnWorld-Latent.github.io
code: https://github.com/alibaba-damo-academy/RynnWorld-Latent
institutions:
- alibaba
related:
- ./alibaba.md
- ./paper-rynnvla-latent.md
- ./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md
- ../concepts/world-action-models.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
sources:
- ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
- ../../sources/papers/rynnworld_latent_arxiv_2610_36791.md
- ../../sources/repos/rynnworld_latent.md
- ../../sources/sites/rynnworld-latent.md
- ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
original: ../../sources/papers/rynnworld_latent_arxiv_2610_36791.md
summary: 'RynnWorld-Latent（arXiv:2610.36791v1，CUHK/阿里达摩院/湖畔实验室）以冻结 RynnLAM 提取的 608 维 3D 连续潜在动作（512 运动+64 全局动作+32 相机）作统一跨本体条件接口，在无文本前提下基于 Cosmos3-Edge（3.37B）预训练跨 23 个数据源（6,190 h / 5.535 亿帧），凭借双塔分离与逐潜帧零初始化 FiLM/Gate 局部注入实现可控动态生成与数字遥操作/RynnEdit 首帧替换合成（84.8M 帧 RynnWorld-Latent-80M），全面推高 LIBERO-Plus 及 Marvin-WUJI/Astribot-S1 双平台真机 π0.5 成功率。'
authors:
  - "Haoyu Zhao"
  - "Yinzhou Tang"
  - "Zixuan Wang"
  - "Minghao Zhu"
  - "Dongchi Huang"
  - "Xingyue Zhao"
  - "Qin Zhao"
  - "Kehan Li"
  - "Siteng Huang"
  - "Xin Li"
  - "Zhenyu Zeng"
  - "Mingxiu Chen"
  - "Deli Zhao"
  - "Zhongyu Li"
---

# RynnWorld-Latent: A Cross-Embodiment World Model Conditioned on Universal Latent Actions

**RynnWorld-Latent** 是香港中文大学、阿里巴巴达摩院与湖畔实验室联合推出的**通用潜在动作条件跨本体世界模型**（arXiv:2610.36791v1，Apache-2.0 代码与微调权重开源），将姊妹工作 [RynnVLA-Latent](./paper-rynnvla-latent.md) 中的 3D 潜动作（RynnLAM）作为世界模型的统一可控输入，把人类视频、仿真视频与异构机器人视频统一进同一个无文本物理预测与数据合成引擎。

> 署名核对（2027-01-02）：[arXiv:2610.36791v1 作者元数据](https://arxiv.org/abs/2610.36791v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

采用冻结 **RynnLAM** 编码器提取精确对齐视频时序压缩率（4 帧步长）的 **608 维连续潜在动作描述子**，经 **Two-Tower Split 编码器 + 全局自注意力 token + 逐帧零初始化加法门控与 FiLM 调制**注入 **Cosmos3-Edge（3.37B）** 整流扩散骨干，实现跨人类/真机/仿真的统一预训练，后训微调轻量目标本体动作编码器 `E_ψ` 同时驱动交互式数字遥操作与跨形态数据引擎。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RynnLAM | Rynn Latent Action Model | 冻结的 3D 落地潜在动作提取器，输出 608 维连续过渡描述子 |
| MoT | Mixture-of-Transformers | 论文采用的 `Cosmos3-Edge` 无 AdaLN 混合变换器视频基础模型结构 |
| FiLM | Feature-wise Linear Modulation | 对每个未来视频潜帧 `j` 注入 `(1 + γ_j) · q + β_j` 的逐通道调制 |
| CFG | Classifier-Free Guidance | 训练中按 0.1 概率独立丢弃整段/操作 slice/相机 slice 的动作条件引导 |
| RynnEdit | Robot-Centric First-Frame Editing | 用人类手部抹除渲染（Ego2Robot 风）或图像编辑生成机器人首帧的预处理管线 |

## 为什么重要

1. **用连续 3D 潜动作彻底绕开“跨机器人动作维数/坐标系不统一”的扩展瓶颈：** 无需为每种机械臂、灵巧手和人类手设计手工对齐或等待动作标签，直接把 DROID、RoboMIND、AgiBot、HowTo100M、EgoDex 与 RoboCasa 等 **23 个源（5.535 亿帧）** 在同一接口下联合预训练（消融表 3 显示文本条件化 PSNR 在 Marvin/Astribot 上比潜动作界面低约 2.06–2.36 dB）。
2. **用“双通道 + 逐潜帧绝对索引对齐”解决无 AdaLN 视频主干的精控注入问题：** 利用 81 帧视频经 `4×16×16` Wan2.2 VAE 刚好压为 21 个潜帧（即 **20 个状态转移**）而 RynnLAM 步长刚好为 **4 帧**的严格同拍特性，第 `j` 个动作精准调制第 `j` 个未来潜帧，移除逐帧对齐后 PSNR 直接掉落 0.72–0.88 dB。
3. **验证合成数据对静/动态、手/夹爪双异构平台策略的正向拉升：** 在固定 **54-DoF 灵巧手平台（Marvin-WUJI）** 与 **轮式移动双臂平台（Astribot-S1）** 的闭环 35 试验/任务评测中，数字遥操作与 `RynnWorld-Latent-80M` 中训均稳定超越纯真机、`RynnWorld-Teleop` 与 `Ego2Robot`。

## 核心原理与机制

### 1. 严格步长对齐的 608D 潜在动作接口（§3.2）

- **描述子分解（Eq. 2）：** `z_j = [z_j^m ∈ R^512 ; z_j^a ∈ R^64 ; z_j^c ∈ R^32] ∈ R^608`，前 576 维表示手/末端三维运动与全局交互，后 32 维专门承载相机视点变化；按 8,000 条样本的 `1%/99%` 分位数归一化至 `[-1, 1]` 并截断。
- **时序对齐设计：** 81 帧片段由 Wan 因果 VAE 压成首帧 `c` 加 20 步未来潜帧；4 帧步长提取使得每个潜动作 `z_j` 与未来潜帧 `x_j`（`j=1..20`）形成 1 对 1 索引对应。

### 2. 双塔分离编码与无文本双通路条件架构（§3.3–§3.4）

1. **全局通路（Two-Tower Split）：** 因 Cosmos3-Edge 原动作槽维度不匹配，用 `5×` 学习率重新初始化**操作塔（576D）+ 相机塔（32D）**双线性映射及零初始化残差 MLP（Eq. 3），输出 token `τ_j` 参加联合自注意力。
2. **局部帧对齐通路（Frame-Inject + FiLM，Eq. 4）：** 在第一个 Transformer Block 之前，将 `τ_j` 映射为调制缩放/偏置 `(γ_j, β_j)` 与零初始化逐通道门控 `g`，按 **`q ← (q ⊙ (1 + γ_j) + β_j) + g ⊙ τ_j`** 直接作用在未来第 `j` 帧所有视觉 token 上（第 `0` 帧条件帧不变）。由于初始全部门控为零，局部视觉修正精确恒等初始化。
3. **无文本整流流目标与独立 Slice CFG（§3.4）：** 在 480p 多长宽比桶下以 Rectified Flow 预测速度场（20k 步，batch 512）；训练以 0.1 概率独立丢弃整段、576D 手部或 32D 相机信号，推理支持双分支引导（`guidance = 1.15`）。

### 3. 目标机器人适应与两大合成数据引擎（§3.5）

- **目标机器人微调：** 用含真机 3,850 条 6 任务语料的 95% 适配视觉分布，随后引入轻量目标编码器 `τ_j^u = E_ψ(u_j)` 映射原生机器人控制信号（支持 Marvin-WUJI 54-DoF 灵巧手以及 Astribot-S1 带底座 12D/双臂动作）。
- **数字遥操作引擎：** 直接接收人类穿戴遥操作（Vive/Manus 手套）重定向动作实时生成配对观测，无真机磨损生成完整示范。
- **RynnEdit + 潜动作合成（`RynnWorld-Latent-80M`）：** 从 EPIC-KITCHENS（2.5M）、EgoDex（80.8M）与 Something-Something（1.5M）提取原始潜动作 `A^s`，首帧经 RynnEdit（手部抹除渲染或 `Qwen-Image-Edit` 直接换机器人外观）生成目标首帧后，由模型回放近似迁移运动，配 IK 伪动作与严格滤波产出约 **8,480 万帧（~800 小时）**合成数据做 VLA 中训。

## 项目流程图

```mermaid
flowchart TB
  Corpus["跨本体预训练 23 数据集 (319M 真机 + 104M 仿真 + 130M 人类 = 553.5M 帧)"] --> LAM["冻结 RynnLAM (每4帧提取 608D 潜动作: 576 操作 + 32 相机)"]
  LAM --> Train["Cosmos3-Edge 3.37B: 双塔编码 + 逐帧零初始化 FiLM/Gate + 独立 CFG Dropout"]
  Train --> Adapt["目标机器人后训练 95% 语料 + 轻量编码器 E_ψ (适配 Marvin-WUJI 与 Astribot-S1)"]
  Adapt --> Mode1["引擎1: 交互式数字遥操作 (原生控制输入 → 配对视频-动作轨迹)"]
  LAM --> Edit["RynnEdit 首帧机器人化 (抹除渲染或 Qwen-Image-Edit)"]
  Edit --> Mode2["引擎2: 潜动作迁移生成 → IK 伪动作重标 → 滤波产出 84.8M 帧 RynnWorld-Latent-80M"]
  Mode1 & Mode2 --> VLA["上游中训/混合微调 π0 / π0.5 下游闭环策略"]
```

## 源码运行时序图

以下时序依据官方仓库 [`alibaba-damo-academy/RynnWorld-Latent @ f3ad876`](https://github.com/alibaba-damo-academy/RynnWorld-Latent) 实查关键模块绘制，覆盖训练入口 [`scripts/train.py`](https://github.com/alibaba-damo-academy/RynnWorld-Latent/blob/main/scripts/train.py)、核心猴补丁注入 [`rynnworld_latent/action_conditioning.py`](https://github.com/alibaba-damo-academy/RynnWorld-Latent/blob/main/rynnworld_latent/action_conditioning.py) 与评测滚动入口 [`scripts/inference/rollout.py`](https://github.com/alibaba-damo-academy/RynnWorld-Latent/blob/main/scripts/inference/rollout.py)：

```mermaid
sequenceDiagram
  participant CLI as "scripts/inference/rollout.py / train.py"
  participant Cond as "rynnworld_latent/action_conditioning.py"
  participant Data as "RynnWorldManifestDataset"
  participant Inf as "rynnworld_latent/inference.py"
  participant Cos as "Cosmos3-Edge MoT + Wan2.2 VAE"

  CLI->>Cond: 读取环境变量启用 TOWER_SPLIT=1 / FRAME_INJECT=1 / FILM=1
  Cond->>Cos: Monkey-patch 替换双塔 DomainAwareLinear 并挂接 frame_gate / frame_film
  CLI->>Data: 解析 chunks_*.jsonl + 校验 action_stats.json (608-dim q01/q99 归一化)
  CLI->>Inf: load_world_model() 加载 safetensors/DCP 权重 (支持 --no-ema 直读 net.*)
  CLI->>Inf: build_rollout_batch() 构建 81 帧 + 20 潜动作序列规划
  Inf->>Cos: generate_samples_from_batch() 执行 35 步整流去噪 + Action CFG (1.15/1.5)
  Cos-->>CLI: Wan2.2 VAE 解码生成视频并计算 gen vs gt PSNR 与 motion ratio
```

## 评测与实验证据

### 1. 世界模型预测精度（DreamDojo GR-1 三基准 & 双真机平台，Table 2–3）

- **GR-1 公开测试集（人类迁移未见交互物体，Table 2）：** In-lab Eval **PSNR 21.42 / SSIM 0.82 / LPIPS 0.20**；EgoDex Eval **20.89 / 0.81 / 0.19**（优于 DreamDojo-14B 的 20.53 / 0.79 / 0.21）；DreamDojo-HV Eval **19.22 / 0.79 / 0.21**。
- **自建双平台验证集（Table 3）：**
  - **Marvin-WUJI（54-DoF）：** PSNR **21.86** / SSIM **0.80** / LPIPS **0.12**（全面领先 Cosmos3-Edge 20.03、Cosmos3-Nano 20.09 与 RynnWorld-Teleop 20.89；去潜动作预训练掉到 21.32，去帧对齐降到 21.14，文本替代掉到 19.80）。
  - **Astribot-S1（含移动底盘）：** PSNR **15.96** / SSIM **0.60** / LPIPS **0.34**（明显高于 Cosmos3-Nano 14.22 / 0.53 / 0.45；Teleop 不支持底座移动标 N/A）。

### 2. 下游 VLA 策略闭环成功率（LIBERO 仿真 + 4 项真机各 35 试验，Table 4 & Table 6）

| 下游策略与数据设置 | LIBERO / Plus | Marvin: Plate-Place | Marvin: Plate-Wipe | Astribot: Steak-Serve | Astribot: Plate-Retrieval |
|---|---|---|---|---|---|
| `π0`（Real only） | 94.4% / 53.6% | 80.00% | 71.43% | 37.14% | 45.71% |
| `π0`（**+ RynnWorld-Latent-80M** / Digital Teleop） | **96.1% / 79.4%** | 85.71% / **88.57%** | 82.86% / **94.29%** | 48.57% / **51.43%** | **54.29%** / 51.43% |
| `π0.5`（Real only） | 96.9% / 84.4% | 82.86% | 77.14% | 40.00% | 45.71% |
| `π0.5`（Digital Teleop only / Real+Teleop） | — | 57.14% / **91.43%** | 54.29% / **91.43%** | 28.57% / **54.29%** | 31.43% / **57.14%** |
| **`π0.5` + RynnWorld-Latent-80M + Real** | **97.8% / 84.8%** | **94.29%** | **97.14%** | **60.00%** | **68.57%** |

对照同组 Real+RynnWorld-Teleop（Marvin 两任务 85.71% / 82.86%）和 Real+Ego2Robot（88.57% / 91.43%），`π0.5 + RynnWorld-Latent-80M` 在 4 任务均取最高成绩；对 `π0` 在 LIBERO-Plus 抗扰动基准净提 **+25.8 个百分点**。

## 与其他工作的对比

- **对比视频世界模型基线（DreamDojo / Cosmos3 / RynnWorld-Teleop）**：EgoDex 公开集优于 DreamDojo-14B（PSNR **20.89** vs 20.53）；Marvin-WUJI（54-DoF）PSNR **21.86** 领先 Cosmos3-Edge（20.03）、Cosmos3-Nano（20.09）与 RynnWorld-Teleop（20.89）；Astribot-S1（含移动底盘）PSNR **15.96** 高于 Cosmos3-Nano（14.22），而 RynnWorld-Teleop 不支持底座移动。
- **对比下游真实/仿真数据增强基线**：`π0.5 + RynnWorld-Latent-80M + Real` 在 4 项真机任务均取得最高成功率（Marvin **94.29% / 97.14%**、Astribot **60.00% / 68.57%**），高于 Real+RynnWorld-Teleop（Marvin 85.71% / 82.86%）与 Real+Ego2Robot（88.57% / 91.43%）；在 LIBERO-Plus 上对 `π0` 净提升 **+25.8 个百分点**。

## 工程实践与开源状态

- **代码与检查点（Apache-2.0，`alibaba-damo-academy/RynnWorld-Latent @ f3ad876`）：**
  - 仓库公开完整训练入口（`scripts/train.py`）、目标平台后训练配方（`scripts/posttrain/astribot_s1.sh`、`marvin_wuji.sh`）、推理（`scripts/inference/rollout.py`）、`cross_action_transfer.py`、`rynnworld_latent/action_conditioning.py` 与 `data/` 中 3 条工作样例块（不用下载大海量数据集即可端到端 smoke test）。
  - HF `Alibaba-DAMO-Academy/RynnWorld-Latent` 与 ModelScope 均已托管主微调 film 权重（评估已释放 safetensors 权重时务必加 `--no-ema` 并导出与训练一致的 `RYNNWORLD_ACTION_*` 环境变量）。
- **外部/门控资产边界与数据口径差异说明：**
  - 训练所依底层 NVIDIA **Cosmos3-Edge（3.37B）与 Wan2.2_VAE 属于 HF Gated 权重**，需向 NVIDIA 申请权限；`rynnlam/` 子目录仅捆绑了推理、打标及 LARYBench 评测代码，**RynnLAM 训练源码不在本仓内**；全量 84.8M 帧 `RynnWorld-Latent-80M` 合成集及硬件遥操作驱动未随仓发放。
  - **两处预训练数据口径差异：** 论文 `arXiv:2610.36791v1` Table 1 统计预训练覆盖 **23 个数据集、6,189.99 小时、256.7 万回合、5.535 亿帧**；官方仓库 README 描述公开发布的 v3 film 检查点配方覆盖 **32 个数据集、>2.65 亿帧**——对应论文全量基线报告与公开发布检查点所用的实际配比。

## 局限与风险

1. **潜动作包含背景/相机共变信号（§5 原文 Limitations）：** RynnLAM 由观测帧差自监督抽取，不可避免掺入相机运动与视角 appearance 信息，定性动作跟随与高 PSNR 本身不等同于严格物理因果可识别性。
2. **数据合成管线“图像生成”与“伪动作标注”各自独立：** 合成观测由世界模型滚出，而伪动作来自手部重定向+逆运动学，两者虽在帧索引上同步并做了平滑与相互作用滤波，依然不能严格保证无穿模与物理一致；且真实策略试验各 35 次属于有明确正向趋势观测，未必构成严格统计显著性。
3. **仍然依赖目标机器人后训练适配：** 表 2–3 测试的是目标本体适配后对“同一任务族新示教”的泛化，尚未证明零样本迁移到完全未见新机器人硬件形态上的动作条件生图精度；单纯仅用数字遥操作数据（57.14% 等）依然低于全真机（82.86%）。
4. **中训收益未完全剥离“额外计算量+额外数据量”：** 下游中训环节引入了额外 800 小时样本及优化步数，论文审慎指出实验比较未能彻底拆分生成保真度贡献与纯算力/数据扩容贡献。

## 结论

RynnWorld-Latent 验证了“以 3D 连续潜动作作为人类、仿真、双臂灵巧手与轮式移动机器人的跨本体统一世界模型接口”的极高可扩展性，并通过逐潜帧绝对对齐注入大幅提升了世界生成保真与合成数据对下游 `π0/π0.5` 的赋能效果。

- **跨本体世界模型研发选型：** 多本体共享预训练优先用 **RynnLAM / 潜动作 + 逐帧调制**统一条件信号，仅在最终目标机器人后训期用极轻量化 `E_ψ` 编码器接入具体控制自由度。
- **使用开源权重运行清单：** 部署 `Alibaba-DAMO-Academy/RynnWorld-Latent` 推理请务必同步开启 `RYNNWORLD_TEXT_FREE=1`、`RYNNWORLD_ACTION_TOWER_SPLIT=1`、`RYNNWORLD_ACTION_FRAME_INJECT=1`、`RYNNWORLD_ACTION_FILM=1` 及 `--no-ema`；若需继续微调应按 README 流程先申请 NVIDIA Cosmos3-Edge 门控权限并转为 DCP 格式。
- **与孪生论文配合阅读：** 对理解 608D 潜动作 RynnLAM 自身的训练构造细节必须并读 [RynnVLA-Latent](./paper-rynnvla-latent.md)；做纯手骨流式实时数字遥操作比较可对比 [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发全景与达摩院 Rynn 系列演进
- [RynnVLA-Latent](./paper-rynnvla-latent.md) — 上游构建 RynnLAM 3D 连续潜动作表示并用于 VLA 预训练的姊妹论文
- [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md) — 同团队采用显式 2D 手部骨架条件化的 40 FPS 数字遥操作工作
- [World Action Models（WAM）](../concepts/world-action-models.md) · [Generative World Models](../methods/generative-world-models.md) · [VLA](../methods/vla.md)
- [10-28 具身智能小站 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 参考来源

- [RynnWorld-Latent 论文归档](../../sources/papers/rynnworld_latent_arxiv_2610_36791.md) — `arXiv:2610.36791v1` 全文核对（含 Table 1–6 及 Appendix A–D）
- [RynnWorld-Latent 源码归档](../../sources/repos/rynnworld_latent.md) — `alibaba-damo-academy/RynnWorld-Latent @ f3ad876` 与 HF 权重核查
- [RynnWorld-Latent 项目页归档](../../sources/sites/rynnworld-latent.md)
- [森兰克具身每周操作整理（2026-10-26）](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md) · [具身智能小站 10-28 期](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)
- 官方入口：[arXiv:2610.36791](https://arxiv.org/abs/2610.36791) · [项目页](https://alibaba-damo-academy.github.io/RynnWorld-Latent.github.io) · [GitHub 仓库](https://github.com/alibaba-damo-academy/RynnWorld-Latent) · [HF 模型库](https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-Latent)

## 推荐继续阅读

- [arXiv:2610.36791v1 HTML 原文](https://arxiv.org/html/2610.36791v1) — 查看 23 数据集明细表、Ego2Robot 复现质量门阈值（Appendix D）及双平台真机对比细节
- [RynnWorld-Latent TRAINING_GUIDE](https://github.com/alibaba-damo-academy/RynnWorld-Latent/blob/main/docs/TRAINING_GUIDE.md) — 了解 DCP 检查点转换、依赖版本钉定与各开关含义
