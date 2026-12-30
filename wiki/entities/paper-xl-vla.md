---
type: entity
project_id: xl-vla
arxiv: "2603.10158"
project: https://xl-vla.github.io
code: https://github.com/EmptyBlueBox/DexLatent
venue: "CVPR 2026 Highlight"
tags:
  - paper
  - dexterous-manipulation
  - vla
  - cross-embodiment
  - latent-action
  - ucsd
  - amazon
  - berkeley
topic:
  - vla
  - manipulation
status: complete
updated: 2026-12-30
original:
  - ../../sources/papers/xl_vla_arxiv_2603_10158.md
sources:
  - ../../sources/papers/xl_vla_arxiv_2603_10158.md
  - ../../sources/sites/xl-vla.md
  - ../../sources/repos/dexlatent.md
  - ../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md
related:
  - ./paper-unidex.md
  - ./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md
  - ./paper-do-as-i-do.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
summary: "XL-VLA（CVPR 2026 Highlight，arXiv:2603.10158，UCSD/Amazon FAR/UC Berkeley）：提出无需配对示教的自监督跨手潜动作空间 DexLatent（关节限位内随机采样 + 可微 FK 捏合距离/方向对齐），冻结后接入 π₀ 替代原状态/动作通道；在 4 只灵巧手×10 任务（~2M 帧）联合训练上总均成功率由 0.32 升至 0.72（+40 个百分点），xArm+G1 跨机器人共训由 0.525 升至 0.825；仅 DexLatent 自编码器（MIT）已开源，完整 VLA 代码未发布且 HF 数据集返回 401。"
---

# XL-VLA：面向视觉-语言-动作模型的跨手潜在表示

**XL-VLA**（*Cross-Hand Latent Representation for Vision-Language-Action Models*，[arXiv:2603.10158](https://arxiv.org/abs/2603.10158)，CVPR 2026 Highlight）由 **加州大学圣迭戈分校（UC San Diego）**、**亚马逊 FAR（Amazon FAR）** 与 **加州大学伯克利分校（UC Berkeley）** 提出，针对异构灵巧手动作空间难以共享的问题，构建自监督跨手潜动作空间并直接嵌入 π₀ 等标准 VLA 架构。

## 一句话定义

**一种无需配对示教数据的跨灵巧手潜动作 VLA 框架：仅用各手关节限位内随机采样 + 可微正运动学（FK）捏合几何对齐损失预训练多头 VAE 自编码器，冻结后作为统一动作接口接入 π₀ 实现多手混训与零样本手–任务迁移。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FK | Forward Kinematics | 可微正运动学；用于把解码关节角映射为指尖位置计算捏合对齐损失 `L_2` |
| VAE | Variational Autoencoder | 本文构建跨手潜空间的多头变分自编码器（每手专属 MLP 编码/解码器） |
| LAD | Latent Action Diffusion | 需配对/有监督数据的潜空间重定向基线，在 Latent Replay 实验中与本文对比 |
| PSR | Partial Success Rate | 零样本未见任务评测指标：双臂任务仅完成一半时记 0.5 |
| VLA | Vision-Language-Action | 基于 PaliGemma 骨干与动作专家的视觉-语言-动作策略 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 加州大学圣迭戈分校（UCSD）、亚马逊 FAR（Amazon FAR）、加州大学伯克利分校（UC Berkeley） |
| **发表** | CVPR 2026 Highlight（仓库确认 `2026.02.22` 录用、`2026.04.08` 获选 Highlight；arXiv:2603.10158v1） |
| **覆盖硬件** | 双 7-DoF xArm + 4 手（Ability 12/6、Inspire 12/6、X-Hand1 12、Paxini DexH13 4 指 16/3）；另有 Unitree G1 + Inspire |
| **自建数据集** | 10 项双手任务 × 4 手 × 50 示范 = 2,000 条示范（~2M state-action pairs），前置单目 RealSense L515 |
| **开源状态** | **部分开源**：[EmptyBlueBox/DexLatent](https://github.com/EmptyBlueBox/DexLatent)（MIT）仅开源 `HandLatent` 潜空间模块与 demo/权重；完整 VLA 训练/部署代码未发布；HF 数据集返回 HTTP 401 |

## 为什么重要

- **零配对轨迹对齐异构灵巧手：** 传统跨手潜空间往往依赖配对重定向数据（如 LAD），而 XL-VLA 只在各手关节限位内**随机采样**，靠可微 FK 对齐拇指–四指捏合向量距离与方向即可学出物理语义一致的潜空间，甚至兼容 4 指手（Paxini DexH13）。
- **即插即用且不泄露手型标签给 VLA：** 冻结 `{E_h, D_h}` 后，手型身份 `h` 仅用来路由编解码器而不作为显式 token 喂给 VLA 骨干，迫使主干学习与本体无关的操作策略。
- **跨手与跨机器人双重正迁移：** 不仅在 4 只手 10 任务上将共享 π₀ 总均成功率从 **0.32** 拉升至 **0.72**，在双臂 xArm 与人形 G1 跨机体共训中也把 G1 四任务均值从 **0.525** 提升至 **0.825**（+57% 相对提升）。

## 流程总览

```mermaid
flowchart LR
  Rand["各手关节限位内\n随机采样 q^(h)"] --> Enc["专属编码器 E_h\n(MLP → 高斯潜变量 z)"]
  Enc --> Dec["多手解码器 D_t\n(含本手重构与跨手解码)"]
  Dec --> L1["L1: 本手关节 MSE"]
  Dec --> FK["可微 FK → 拇指-手指向量"]
  FK --> L2["L2: 捏合距离 + 方向对齐\n(exp 权重偏重紧捏合)"]
  Enc --> L3["L3: 标准高斯 KL 正则"]
  L1 --> Opt["联合优化并冻结 {E_h, D_h}"]
  L2 --> Opt
  L3 --> Opt
  VL["单目 RGB + 语言指令"] --> VLA["π0 VLA 骨干\n(PaliGemma + 动作专家)"]
  Opt -. "潜动作块 z_t (64帧@20Hz)" .-> VLA
  VLA --> ZHat["预测下一潜块 z_hat_{t+1}"]
  ZHat --> DTarget["目标手解码器 D_h\n输出关节指令"]
```

## 核心原理（方法栈）

### 1）自监督跨手潜动作空间（§3.2）

每只手 `h` 配轻量 MLP 编码器/解码器（最终选定隐层 `128→64`、潜维 `L_32`）。联合损失 `L_latent = L_1 + L_2 + β L_3`（`β=1e-5`）：

- `L_1`：本手关节角 MSE 自重构；
- `L_2`：源手 `s` 编码后经跨手解码器 `D_t` 输出，用可微 FK 计算拇指–四指指尖位移向量 `δ_ij`，加权惩罚距离平方差（`λ_dis=2000.0`）与方向余弦差（`λ_dir=5.0`），权重 `w = exp(-12.0 ||δ_ij^(s)||_2)` 强调紧捏合姿态（4 指 Paxini 跳过小指对）；
- `L_3`：标准高斯先验 KL 正则。

### 2）与 π₀ VLA 集成（§3.1 & Appendix 6.3）

冻结所有 `E_h`/`D_h`；将上一 64 帧（20 Hz = 3.2 s）绝对关节位姿块经 `E_h` 编码替换 π₀ 原状态 token，由动作专家预测下一连续潜动作块 `ẑ_{t+1}` 再经 `D_h` 解码为目标手指令。8×H100（BS=128，60K steps）单多任务策略训练约 10 h。

## 实验与评测

### 跨手联合训练（10 任务 × 4 手，每任务 10 次试验，Table 2）

| 模型 | Ability | Inspire | Paxini | XHand | **总均值** |
|---|---:|---:|---:|---:|---:|
| π₀（变长原关节空间） | 0.37 | 0.27 | 0.35 | 0.29 | **0.32** |
| **XL-VLA** | **0.73** | **0.68** | **0.78** | **0.70** | **0.72（+40%）** |

> *原文纠偏注记：* 论文 §4.1 正文写 “increases the mean success rate from 0.55 to 0.90 (+0.35)”，核对 Table 2 可见 `0.55→0.90 (+35%)` 实际对应 **PC（Push Cans）单列均值**，而非全表总均值（**0.32 → 0.72, +40%**）。

- **G1 跨机器人共训（Table 6，4 任务）：** π₀ 0.525 → **XL-VLA 0.825**（+57% 相对提升）。
- **Latent Replay 对比 LAD（Table 4）：** Ability+Inspire 0.60 → **0.82**；Paxini+XHand 0.61 → **0.81**。
- **消融（Table 5）：** 去 `L_1` 重构误差 5.476→61.672；去 `L_2` 跨手方向误差 11.857→62.733 / 10.492→71.765；潜维扩至 `L_128` 反而削弱跨手不变性。
- **零样本未见手–任务（Fig. 4）：** 在所有留出组合上不低于 `π₀+RT`（单手 XHand 训练再运动学重定向）。

## 结论

**XL-VLA 用“随机采样 + 可微 FK 捏合对齐”彻底摆脱了跨手对齐对配对示教数据的依赖，是异构灵巧手统一接口中最轻巧、最易接入现有 VLA 的路线之一。**

1. **紧捏合加权 `L_2` 是跨手可用性的命门** — 消融显示去掉 `L_2` 方向项后跨手方向误差暴增约 4–5 倍；仅做重建不保跨手语义。
2. **潜维不宜盲目做大** — `L_32` 在重构、连续性与跨手不变性间最均衡；盲目升至 `L_128` 会退化。
3. **跨手潜空间还能惠及跨机器人共训** — 同一套接口把桌面 xArm 数据成功正迁移到 G1 人形（+30 个百分点）。
4. **注意论文 §4.1 笔误** — 引述主结果应采用 Table 2 实测总均值 **0.32→0.72**，勿沿用正文误抄的 PC 列数值 0.55→0.90。
5. **代码仅覆盖潜空间层** — 复现完整 VLA 策略需自行将 `HandLatent` 编解码器接入 `openpi`/π₀ 训练管线，且当前 HF 数据集入口返回 401。

## 与其他工作对比

| 对象 | 差异 |
|---|---|
| [UniDex](./paper-unidex.md) | UniDex 用手工定义 82 维功能槽位（FAAS）+ 3D 点云 + 人视频预训练；XL-VLA 用自监督连续潜空间对齐 + 纯真机 2D 多手遥操数据 |
| [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) | EgoScale 聚焦 2 万小时第一视角人类视频的规模律；XL-VLA 聚焦多款真机灵巧手间的共享动作表示与零样本组合泛化 |
| [Do as I Do](./paper-do-as-i-do.md) | Do as I Do 是单目人类视频转轨迹的数据上游管线；XL-VLA 是跨手策略动作空间接口层，二者可互补串联 |

## 源码运行时序图

以下时序图对齐官方仓库 [`EmptyBlueBox/DexLatent`](../../sources/repos/dexlatent.md) 的 `HandLatent/train.py`、`HandLatent/infer.py` 与 `HandLatent/model.py`（未在本地运行验证）：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI (uv)
  participant Train as HandLatent/train.py
  participant Trainer as CrossEmbodimentTrainer (model.py)
  participant Infer as HandLatent/infer.py
  participant IK as HandLatent/ik.py (pink_align_arm)
  participant Vis as HandLatent/visualize.py (Rerun)

  User->>Train: uv run -m HandLatent.train --num_steps 1000
  Train->>Trainer: 实例化 4 手配置 (xhand/ability/inspire/paxini)
  loop 每个训练步
    Trainer->>Trainer: 随机采样 + encode() + 跨手 decode_from_latents()
    Trainer->>Trainer: 计算重构与 compute_pinch_loss()
  end
  Trainer-->>User: 保存 Checkpoints/<ts>/checkpoint_epoch_XXXX.pt
  User->>Infer: uv run -m HandLatent.infer
  Infer->>Trainer: 加载权重并 encode/decode Dataset/demo.npz
  Infer->>IK: 调用 pink_align_arm 对齐 7-DoF 机械臂姿态
  Infer->>Vis: visualize_hand_motion 渲染源轨迹与四手解码结果
```

*注：仓库实际同时包含手臂与手潜变量（`latent_arm` / `latent_hand`）及 Pink IK 对齐；π₀ VLA 策略训练/部署代码不在本仓内。*

## 局限与风险

- **无触觉/力感知：** 仅对齐关节与指尖几何位置，未显式编码接触力或滑移状态，难保精细力控任务一致性。
- **VLA 训练代码与完整数据集暂未开放：** `DexLatent` 仅含自编码器模块；HF 数据集 `GqJiang/XL-VLA` 当前返回 HTTP 401（受限或未公开）。
- **需前置手动指节语义对应：** `L_2` 仍需人工指定各手拇指与其余手指的编号对应（如为 4 指 Paxini 删除小指对）。
- **纯 2D 单视角输入：** 依赖前置固定 RealSense L515，视角变动与遮挡鲁棒性未系统评测。

## 工程实践

| 项 | 核查结论（2026-12-30） |
|---|---|
| 官方仓库 | [EmptyBlueBox/DexLatent](https://github.com/EmptyBlueBox/DexLatent)（MIT 许可，最近推送 2026-07-03，137 stars） |
| 已发布内容 | `HandLatent` 自编码器（训练/推理/Rerun 可视化）、`Dataset/demo.npz`、`Checkpoints/20260311_225425/checkpoint_epoch_1000.pt` |
| 未发布内容 | 完整 π₀ VLA 策略训练与真机部署代码；HF 数据集 `GqJiang/XL-VLA` 返回 HTTP 401（不可匿名下载） |
| 复现门槛 | 仅复现 `DexLatent` 轻量级（`uv run -m HandLatent.infer`）；完整多手 VLA 训练论文采用 8×H100 80 GB ≈ 10 h |
| 源码运行时序图 | 见上文（对齐 `HandLatent/{train,infer,model,ik,visualize}.py`） |

## 关联页面

- [跨本体迁移纵深路线](../../roadmap/depth-cross-embodiment.md) — Stage 1 统一接口（自监督跨手潜动作空间）
- [VLA 纵深路线](../../roadmap/depth-vla.md) — Stage 3 数据与 Scaling
- [UniDex](./paper-unidex.md) — 功能槽位 FAAS 与 3D VLA 对照
- [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) — 人类视频规模律对照
- [Do as I Do](./paper-do-as-i-do.md) — 单目视频转数据上游管线
- [VLA 方法页](../methods/vla.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)

## 参考来源

- [xl_vla_arxiv_2603_10158.md](../../sources/papers/xl_vla_arxiv_2603_10158.md) — 论文 v1 HTML 全文摘录
- [xl-vla.md](../../sources/sites/xl-vla.md) — 官方项目页与 HF 状态核查
- [dexlatent.md](../../sources/repos/dexlatent.md) — 官方 GitHub 仓库入口与开放状态核查
- [深蓝具身智能：2027 年灵巧手要铺开，得解决两件事儿](../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md) — 二手盘点线索

## 推荐继续阅读

- [XL-VLA arXiv HTML 全文](https://arxiv.org/html/2603.10158)
- [XL-VLA 官方项目页](https://xl-vla.github.io)
- [DexLatent GitHub 仓库](https://github.com/EmptyBlueBox/DexLatent)
