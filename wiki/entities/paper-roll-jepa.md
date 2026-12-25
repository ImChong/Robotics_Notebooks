---
type: entity
project_id: roll-jepa
title_en: "Roll-JEPA: Compressing the World Without Losing Control"
arxiv: "2612.37438"
project: https://teee000.github.io/Roll-JEPA/
code: https://github.com/teee000/Roll-JEPA
dataset: https://modelscope.cn/models/yangfan97/roll_jepa_libero/files
venue: arXiv
tags: [paper, tju, hkust, jepa, latent-dynamics, imitation-learning, action-chunking, manipulation, world-models]
status: complete
updated: 2026-12-24
original:
  - ../../sources/papers/roll_jepa_arxiv_2612_37438.md
  - ../../sources/sites/roll-jepa.md
  - ../../sources/repos/roll-jepa.md
sources:
  - ../../sources/papers/roll_jepa_arxiv_2612_37438.md
  - ../../sources/sites/roll-jepa.md
  - ../../sources/repos/roll-jepa.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
  - ../methods/action-chunking.md
  - ./paper-adapolicy.md
  - ./paper-lewm.md
  - ./paper-jepa-policy.md
  - ./paper-rcl-2608-03701-lila-wam-lightweight-latent-reasoning-world-acti.md
  - ../../roadmap/depth-wam.md
summary: "Roll-JEPA（天津大学、HKUST、SUAT，arXiv:2612.37438）：无 EMA / stop-gradient / 防坍缩正则的端到端 JEPA 操作策略，靠双端动作监督与时间分解潜空间滚动实现隐式表征压缩；23–28M 参数单 RTX 5090 训练，LIBERO 97.3%、LIBERO-Plus 86.1%、RoboTwin 2.0 86.3%/83.7%、DexJoCo 64.3%、真机平均 72%。"
---

# Roll-JEPA：不丢控制的轻量世界表征压缩策略 / Compressing the World Without Losing Control

## 一句话定义

**Roll-JEPA 是一种极简端到端联合嵌入预测架构（JEPA）操作策略：用共享编码器和共享动作头在当前与未来两帧同时施加动作监督，并用共享潜空间预测器按动作块递推预测终点特征，从而在不使用目标网络、stop-gradient 或显式防坍缩正则的条件下完成隐式表征压缩。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 在潜空间而非像素空间预测未来表征的架构 |
| BPTT | Backpropagation Through Time | 将终点潜特征损失梯度沿递推预测步反向传播至编码器与预测器 |
| EMA | Exponential Moving Average | 常见 JEPA 防坍缩手段；本文刻意省去目标编码器 EMA |
| BC | Behavior Cloning | 仅用专家示范动作监督的模仿学习基线 |
| PCA | Principal Component Analysis | 本文用于检验 384 维视觉 token 低维子空间可控性的正交分解 |
| CR2C / CR2R | Clean+Randomized to Clean / Randomized | RoboTwin 2.0 混合训练后分别在干净 / 随机场景评测的协议 |
| OSC | Operational Space Control | 操作空间控制接口（如 LIBERO 末端位姿增量动作） |

## 核心信息

| 项目 | 说明 |
|---|---|
| 标题 | *Roll-JEPA: Compressing the World Without Losing Control*（早期仓库标题为 *Temporally Factorized Latent Prediction for Robot Manipulation*） |
| 作者 | Fan Yang¹、Yuting Su¹、Yuncheng You¹、Zesen Gan²、Fugui Fan¹、Ningyuan Zhao¹、Xiaobo Wang³、Peiguang Jing¹* |
| 机构 | ¹ 天津大学（Tianjin University）、² 香港科技大学（HKUST）、³ 深圳理工大学（Shenzhen University of Advanced Technology, SUAT） |
| 发布版本 | arXiv:2612.37438v1 [cs.RO]（2026-12-22，CC BY 4.0，共 25 页） |
| 开源状态 | **部分开源**（截至 2026-12-24）：已公开 **LIBERO base**（无增强 ResNet-18）训练/评测代码与 ModelScope 数据转换工具；未公开增强配方、LIBERO-Plus 评测器、ViT 消融、RoboTwin 2.0 / DexJoCo / Meta-World MT50 代码（标注 `Code release planned`）、AgileX PiPER 真机代码与模型权重 |
| 代码快照 / 许可 | `teee000/Roll-JEPA` @ `e8c281c`；仓库未见 `LICENSE` 文件 |

## 为什么重要

1. **证明小策略靠表征压缩即可匹敌数 B 参数 VLA/WAM**：仅 23–28M 参数（LIBERO 推理去预测器后 19.88M），在单张 RTX 5090 上训练即可在 LIBERO、LIBERO-Plus、RoboTwin 2.0、Meta-World MT50 与 DexJoCo 五个基准逼近甚至超过 870M–4.2B 参量级模型（数据与输入条件各异，需按协议区分）。
2. **揭示「预测 + 动作」互补机制**：未来潜预测负责丢弃难以预测的背景/外观噪声（隐式压缩，有效秩降 79%），双端动作监督负责保住对控制关键的细微差异并抵消表征坍缩。
3. **反直觉消融证据**：仅在未来特征损失中对目标 $z_{t+h}$ 做 [stop-gradient](../concepts/stop-gradient.md)，LIBERO-Plus 就从 79.0% 跌回 69.9%（几乎退化为无未来损失的 69.1%），说明**允许预测梯度反向塑形未来目标表征**才是鲁棒性收益的主要来源。

## 核心原理

### 输入、共享模块与联合目标

从同一条示范轨迹采样时间间隔为 $h$ 的两帧观测 $(o_t, o_{t+h})$，其间执行动作块 $A_t = (a_t, \dots, a_{t+h-1})$，其后执行 $A_{t+h}$。

1. **共享视觉编码器 $E_\theta$**：将 $o_t$ 与 $o_{t+h}$ 映射至 $z_t, z_{t+h} \in \mathbb{R}^d$（$d=384$）。主实验用 ImageNet 预训练 ResNet-18 + 单查询自注意力 adapter；消融另测从零训练 ViT-S（取 `[CLS]` token）。多相机共享权重并拼接特征。
2. **双时间步共享动作头 $\pi_\phi$**：输入 $(z_s, c_s)$（$c_s$ 为可学习任务 ID 嵌入与可选本体位姿），同时预测 $A_t$ 与 $A_{t+h}$。默认用带掩码 L1 回归：
   $$\mathcal{L}_{\text{act}} = \ell_t + \lambda_{\text{next}}\ell_{t+h}, \qquad \ell_s = \frac{1}{h d_a}\sum_{j=0}^{h-1}\|\hat{A}_s[j] - a_{s+j}\|_1$$
   论文指出动作头也支持 Transformer 头或 conditional flow matching 速度场损失（公开仓仅实现 MLP + L1/MSE）。
3. **时间分解共享潜空间预测器 $P_\psi$**：将 $h = nk$ 步动作划分为 $n$ 个长度 $k$ 的动作块 $B_i = (a_{t+ik},\dots,a_{t+(i+1)k-1})$，递推滚动：
   $$u_0 = z_t, \qquad u_{i+1} = P_\psi(u_i, B_i), \quad i = 0,\dots,n-1$$
   仅在终点监督均方误差 $\mathcal{L}_{\text{future}} = \frac{1}{d}\|u_n - z_{t+h}\|_2^2$，梯度经 BPTT 穿过全部滚动步并同时更新 $z_t$ 与 $z_{t+h}$。默认 $n=4, k=4$；$n=1$ 退化为直接预测。
4. **联合优化**：$\mathcal{L} = \ell_t + \lambda_{\text{next}}\ell_{t+h} + \lambda_{\text{future}}\mathcal{L}_{\text{future}}$，默认 $\lambda_{\text{next}} = \lambda_{\text{future}} = 1$。推理时丢弃 $P_\psi$ 与动作投影层，仅执行前 $m \le h$ 步动作再重规划。

### 理论分析（§4，附录 B–C）

- **Proposition 1（无坍缩压缩条件）：** 固定编码器，沿正交基移除方向 $i$ 后分别重新拟合动作头与预测器，记动作风险增量为 $g_i$、预测风险降幅为 $\delta_i$，则保留方向 $i$ 严格降低联合风险当且仅当 $g_i > \lambda_{\text{future}}\delta_i$。若存在可行模型满足 $A_{\text{ctx}} - A > \lambda_{\text{future}} P$（视觉带来的动作收益超过加权预测代价），则常量编码器在全局最优意义下严格次优（不构成对 SGD 收敛的保证）。
- **Proposition 2（外观干扰方差上界）：** 令 $S$ 指定未来物理状态、上下文与专家动作，$V$ 为 $z_{t+h}$ 每维总方差，$V_{\text{nuis}}$ 为同一 $S$ 下不同渲染造成的方差；若动作头 $L$-Lipschitz、视觉相对纯上下文有优势 $\Delta > 0$ 且至少 $\kappa \in (0,1]$ 比例的 $V_{\text{nuis}}$ 不可由 $(S, z_t, A_t)$ 预测，则：
  $$V_{\text{nuis}} \le \frac{P}{\kappa}, \qquad V \ge \frac{\Delta^2}{L^2}, \qquad \frac{V_{\text{nuis}}}{V} \le \frac{L^2 P}{\kappa \Delta^2}$$
  同时指出：若某些外观线索（如静止背景）在整段窗口持续可预测，则仍可能绕过预测惩罚——这解释了为何 `Roll-JEPA + Aug.`（独立增强当前/未来帧）能大幅抬升新背景泛化。

### 流程总览

```mermaid
flowchart TD
    ot["当前观测 o_t (224x224 RGB)"] --> enc1["共享编码器 E_theta"]
    oth["未来观测 o_{t+h}"] --> enc2["共享编码器 E_theta"]
    enc1 --> zt["z_t (384D)"]
    enc2 --> zth["z_{t+h} (384D)"]
    zt --> act1["共享动作头 pi_phi"]
    zth --> act2["共享动作头 pi_phi"]
    act1 --> l1["当前动作损失 L_act(t)"]
    act2 --> l2["未来动作损失 L_act(t+h)"]
    zt --> p1["P_psi (B_0)"]
    p1 --> p2["P_psi (B_1)"]
    p2 --> p3["P_psi (B_2)"]
    p3 --> p4["P_psi (B_3)"]
    p4 --> lf["终点潜空间 MSE 损失 (BPTT 无 stop-grad)"]
    zth --> lf
    l1 --> tot["联合损失 L"]
    l2 --> tot
    lf --> tot
    act1 -. "部署时仅保留 E_theta + pi_phi" .-> deploy["预测 h 步动作，执行前 m 步"]
```

## 源码运行时序图

源码固定至 [teee000/Roll-JEPA @ e8c281c](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2)。下方展示公开 LIBERO **训练主链路**（`scripts/train_eval_roll_jepa.sh` → `train_roll_jepa.py`）；评估入口为 `eval_roll_jepa.py`（单进程）与 `eval_parallel_roll_jepa.py`（`spawn` 多进程并发），评估时调用 `model(pixel_values, state, task_ids)` 不传 `action_sequence`，因此跳过 `predict_future_feature`。

```mermaid
sequenceDiagram
    autonumber
    participant SH as train_eval_roll_jepa.sh
    participant ST as calculate_joint_stats_roll_jepa.py
    participant TR as train_roll_jepa.py
    participant DS as LiberoJointJEPAProprioDataset
    participant LS as models/losses.py jepa_action_loss
    participant PL as models/policy.py CNNBPTTPolicy
    participant EV as eval_parallel_roll_jepa.py
    SH->>ST: 计算或校验 libero_all_stats_proprio7.json
    SH->>TR: 启动训练 (45 epochs, seed=8)
    TR->>DS: 加载四套件 224x224 腕图 + 7D pose + task_id
    TR->>PL: create_jepa_model (ResNet18+3层Adapter, 3x1024 MLP)
    loop 每个 epoch / batch
        DS-->>TR: 当前/未来帧、两段动作块与掩码
        TR->>LS: jepa_action_loss(model, batch, config)
        LS->>PL: encode(pixel_values), encode(future_pixel_values)
        LS->>PL: predict(z_t, state, task_id, actions)
        PL->>PL: predict_future_feature 递推调用 4 次 future_feature_step
        LS->>PL: predict_action(z_{t+h}, future_state, task_id)
        LS-->>TR: L = current_L1 + lambda_next*next_L1 + lambda_feat*MSE
        TR->>TR: loss.backward() + clip_grad_norm + AdamW.step
    end
    TR-->>SH: 保存 checkpoint_epoch_{36,40,44}.pt
    SH->>EV: 多进程并发评估四套件 (每任务 50 回合，执行 9/16 步)
    EV-->>SH: 写入 success_rates.json
```

**关键复现路径：** `CNNBPTTPolicy.__init__` 为兼容历史随机种子先创建整块 `future_action_projection`，再替换为分块维度 `future_action_chunk_size * action_dim`；`unfreeze_epoch=30` 前调用 `set_backbone_frozen(model, True)` 冻结 ResNet-18 骨干并置于 `eval()`。

## 实验与评测

> 以下数字均来自 arXiv:2612.37438v1 与官方仓库 README，本仓库未复跑 GPU 训练或真机试验。各基线的训练数据、输入视角与预训练规模并不完全统一，横向比较须保留协议边界。

### 1. 五大仿真基准与真机结果

| 基准 | 参数 (训练/推理) | 设置与算力 | Roll-JEPA 结果 | 代表基线对照 |
|---|---:|---|---|---|
| **LIBERO**（40 任务，2,000 回合） | 23.18M / **19.88M** | 单腕图+7D pose+task ID；base 单 RTX 5090 约 2 h，推理 4 ms；$(h,m)=(16,9)$ | base **96.7%**（1,934/2,000）<br/>+Aug. **97.3%**（1,946/2,000） | VLA-JEPA 97.2% (2B, 8×A100)<br/>π₀.₅ 96.9% (3.3B)<br/>Cosmos-Policy 98.5% (2B, 64×H100) |
| **LIBERO-Plus**（10,030 实例） | 23M | 复用 LIBERO 检查点零微调 | base **79.0%**<br/>+Aug. **86.1%**（8,635/10,030） | π₀.₅ 85.7% (3.3B)<br/>Cosmos-Policy 82.2% (2B)<br/>ABot-M0 80.5% (4.2B) |
| **Meta-World MT50**（50 任务） | 28M | `corner`+`behindGripper` 224×224；$(h,m)=(8,4)$ | 按任务 **91.7%** / 按难度档 **88.8%**（Easy 96.4, Med 83.6, Hard 89.7, VH 85.6） | Evo-World 91.8% / 91.1% (870M)<br/>FabriVLA 92.0% / 90.0% (880M) |
| **RoboTwin 2.0**（50 双臂任务） | 26M | 单头图 320×240；50 clean + 500 rand/任务；单 RTX 5090 约 23 h，**10.9 GB** 显存；$(h,m)=(32,16)$ | CR2C **86.3%** / CR2R **83.7%**（注：摘要误写 83.2%） | ABot-M0 86.1% / 85.1% (4.2B)<br/>Fast-WAM 91.9% / 91.8% (64 GPUs)<br/>TurboVLA 88.0% / 88.1% (8×H100) |
| **DexJoCo**（6 单臂灵巧任务） | 28M | `rand-obj`；头+腕 224×224；每任务 50 回合；$(h,m)=(24,12)$ | **64.3%**（193/300：Water 88, Mouse 86, Bucket 84, Hammer 60, Glasses 48, Tongs 20） | π₀.₅ 复测 63.7% (3.3B)<br/>AFCE 62.3%<br/>InternVLA-A1.5 62.0% (~3B) |
| **真机 AgileX PiPER** | — | 双外部 RealSense D435，30 Hz 异步 + B 样条平滑，每任务 50 回合 | 插头 **68.0%** (600 示范)<br/>9 mm 叠木块 **76.0%** (400 示范)<br/>均值 **72.0%** | 无未来预测损失：58.0% / 64.0% / 均值 61.0%（**+11.0 pp**） |

> **LIBERO-Plus 视角提示：** 策略仅用腕部相机 + learned task ID（无外置相机与语言指令），因此 Camera 与 Language 扰动不影响其输入（+Aug. 下分别为 100.0% / 100.0%）；真正考验策略的是 Robot state (67.2%)、Background (61.3%)、Layout (73.5%) 与 Lighting (94.1%)。

### 2. 核心消融与表征诊断

- **未来预测梯度与增强（Table 7，ResNet-18）：**
  - 无未来预测损失：LIBERO 93.2% / LIBERO-Plus 69.1%。
  - 仅在未来损失对 $z_{t+h}$ 执行 **stop-gradient**：LIBERO 94.1% / LIBERO-Plus **69.9%**（净增仅 +76/10,030 回合）。
  - 完整 Roll-JEPA（epoch 44）：LIBERO 96.7% / LIBERO-Plus **79.0%**（净增 +994 回合）。
  - 独立增强 `Roll-JEPA + Aug.`（epoch 48）：LIBERO 97.3% / LIBERO-Plus **86.1%**。
- **视觉骨干与从零训练（Table 6，LIBERO）：** 从零训练 ViT 93.85%、从零训练 ResNet-18 93.50%、冻结 ImageNet ResNet-18 92.95%、epoch 30 解冻 ImageNet ResNet-18 **96.70%**。
- **时间分解（Table 8–10，从零训练 ViT-S，epoch 36/40/44 均值）：** 无未来预测 88.78%（Long 70.60%，$r_{\text{eff}}=234.28$）→ 直接预测 1×16 92.37%（Long 79.20%，$r_{\text{eff}}=45.01$）→ 2×8 91.92%（Long 80.33%）→ **4×4 92.95%**（Long 83.47%，$r_{\text{eff}}=49.85$）→ 8×2 92.75%（Long 81.47%）。4×4 相对 1×16 整体 +0.58 pp（95% bootstrap 区间跨 0），Long +4.27 pp 中两项摩卡壶任务占 53/64 净增。
- **闭环 PCA 干预（Table 9，epoch 44，120 同初态回合）：** 将 384 维 token 投影回前 32 主成分再输入冻结动作头——无未来预测 103→73/120（-25.00 pp），Roll-JEPA 4×4 108→**113/120**（+4.17 pp，95% 区间包含 0）。但在通道级均值替换下，替换最敏感的 38 通道会让 4×4 从 108 跌至 67/120，说明低维子空间鲁棒但特定坐标仍敏感。
- **扰动敏感度（Fig. 5–6）：** 48 个相同物理状态上，表征漂移下降 91.8%–93.3%；误差增量 $\Delta\text{GT}$ 在高斯噪声（-16.6%）、对比度（-25.3%）、新背景（-21.0%）上显著改善。
- **动作顺序敏感度（Table 13）：** 反转动作块顺序时，误差罚项占复制误差比例随分解步数增加（1×16 为 31.00% → 4×4 为 35.28% → 8×2 为 39.49%）。

## 与其他工作对比

| 路线 / 代表 | 目标表征与防坍缩机制 | 部署期预测器 | 参数量级与定位差异 |
|---|---|---|---|
| 纯 BC / 无未来预测基线 | 仅动作监督，易依赖伪相关 | 无 | 同架构下 LIBERO-Plus 低 9.9 pp，有效秩高约 4–5 倍 |
| [LeWorldModel](./paper-lewm.md) | 端到端像素 JEPA + SIGReg 分布正则 | 用于规划 | 通用世界模型，依赖显式分布正则防坍缩 |
| [JEPA Policy](./paper-jepa-policy.md) | 动作预测 + 目标特征 `stop-gradient` | 无 | 与本文最直接对比：本文消融显示 detach 目标使 LIBERO-Plus 降 9.1 pp |
| [LiLa-WAM](./paper-rcl-2608-03701-lila-wam-lightweight-latent-reasoning-world-acti.md) | 同组前作：单步终点视觉潜特征监督 | 训练期 | Roll-JEPA 将单步改为动作块递推 BPTT 并强化理论/低秩分析 |
| [AdaPolicy](./paper-adapolicy.md) | 同组前作：EMA 展开头预测**下一动作块**（flow matching） | 无 | 监督落在未来动作空间而非未来视觉特征，无需未来帧输入 |
| VLA-JEPA / π₀.₅ / ABot-M0 | 大规模 VLM/视频预训练 + 多模态指令 | 部分含世界分支 | 0.9B–4.2B 参数支持开放语言与跨任务泛化；Roll-JEPA 聚焦**单环境低成本紧凑策略** |

## 结论

**Roll-JEPA 的真正突破不是「用更小网络卷赢大模型」，而是实证了「可微终点潜预测 + 双端动作监督」可在无 EMA / 无 stop-gradient / 无防坍缩正则下隐式压缩视觉表征，把 23–28M 策略推至可用甚至具有强抗扰性的区间。**

1. **梯度要穿到未来目标**：在同样保留双端动作监督时，切掉未来特征损失的 target 梯度会损失几乎全部 LIBERO-Plus 增益（79.0%→69.9%）。
2. **紧凑不等于低泛化，但持久伪相关需增强补齐**：预测损失擅长压掉不可预测噪声，却压不住跨帧一致的静态背景；独立增强当前/未来帧把新背景得分从 37.1% 拉升至 61.3%，整体 LIBERO-Plus 升至 86.1%。
3. **时间分解的主要收益落在长时程**：相对 1×16 直接预测，4×4 递推整体仅 +0.58 pp（统计区间跨 0），但在 LIBERO-10 上 +4.27 pp 且动作顺序敏感度更高。
4. **选型必须剥离输入与协议红利**：LIBERO-Plus 的 100% Language/Camera 源于策略不使用语言和外置相机；RoboTwin 2.0 指标属于 CR2C/CR2R（混合训练），不可与 C2R 混比；Meta-World MT50 需同时看按任务（91.7%）和按难度档（88.8%）。
5. **复现前先看开源边界**：目前仅可直接复现 LIBERO base（96.70%），增强配方、LIBERO-Plus 评测与其余 3 个仿真基准及真机代码尚未发布，亦无公开权重。

## 工程实践

- **LIBERO base 复现路径**：从 ModelScope 下载 6 个压缩包 → `render_224.py` 按 `states[t]` 动作前渲染（预留 ≥40 GiB）→ 复制 `configs/libero_unfreeze30_roll_jepa.yaml` 替换本机路径 → `calculate_joint_stats_roll_jepa.py` 生成统计 → `EVAL_WORKERS=2 NUM_TRIALS=50 SEED=8 bash scripts/train_eval_roll_jepa.sh 44`。
- **渲染栈锁定**：参考数据使用 **MuJoCo 3.3.7、robosuite 1.4.1、Gym 0.26.2**，而捆绑依赖列表写 robosuite 1.4.0 / Gym 0.25.2；混用会导致渲染相机或接触偏差。
- **论文/摘要/代码差异对照**：

| 条目 | 论文摘要 / 正文 | 论文表格 / 源码 / 主页 | 采信建议 |
|---|---|---|---|
| RoboTwin 2.0 CR2R | 摘要写 `83.2%` | Table 3、Table 14、主页、README 均写 **`83.7%`** | 以逐任务表格与公开记录 **`83.7%`** 为准，注明摘要笔误 |
| LIBERO Adapter 层数 | §5.1 写 `4` 层 | `libero_unfreeze30_roll_jepa.yaml` 为 `depth: 3` | 复现按公开 YAML **3 层** |
| 作者上标 | PDF 首页 `Fugui Fan¹` | 主页 / README 漏标上标 | 以 PDF 为准 |

## 局限与风险

- **无开放语言与跨任务零样本能力**：每个基准独立训练单个策略，LIBERO 使用 learned task ID 而非自然语言指令；面对未见指令或全新任务不能直接泛化。
- **静态背景与铰接物体短板**：无增强下 LIBERO-Plus 新背景仅 37.1%（增强后 61.3%）；DexJoCo 中 `Pinch Tongs`（20%）与 `Fold Glasses`（48%）占全部 107 次失败中的 66 次，说明细粒度铰接接触操作仍是难点。
- **单种子与任务波动**：主要基准与消融多为单训练种子（如 LIBERO seed 8，DexJoCo 1 seed）；4×4 相对 1×16 的 LIBERO-10 优势高度集中在两项摩卡壶任务。
- **理论适用边界**：Proposition 1 仅刻画全局最优风险而非梯度下降动力学，且未排除「利用示范捷径降动作损失」的可能。
- **许可与复现风险**：公开仓无 `LICENSE`、无预训练权重、未覆盖全部论文实验（详见开源状态）。

## 关联页面

- [生成式与世界模型方法综述](../methods/generative-world-models.md)
- [模仿学习](../methods/imitation-learning.md)
- [动作分块（Action Chunking）](../methods/action-chunking.md)
- [AdaPolicy（同组前作：下一动作块监督）](./paper-adapolicy.md)
- [LiLa-WAM（同组前作：轻量潜推理 WAM）](./paper-rcl-2608-03701-lila-wam-lightweight-latent-reasoning-world-acti.md)
- [LeWorldModel（端到端像素 JEPA 世界模型）](./paper-lewm.md)
- [JEPA Policy（stop-gradient 未来特征对照）](./paper-jepa-policy.md)
- [WAM 纵深路线：Stage 3 Joint WAM](../../roadmap/depth-wam.md)

## 参考来源

- [Roll-JEPA arXiv 论文原文归档（2612.37438v1）](../../sources/papers/roll_jepa_arxiv_2612_37438.md)
- [Roll-JEPA 官方项目主页归档](../../sources/sites/roll-jepa.md)
- [Roll-JEPA 官方源码核对归档（e8c281c）](../../sources/repos/roll-jepa.md)

## 推荐继续阅读

- [Roll-JEPA 官方论文（arXiv:2612.37438）](https://arxiv.org/abs/2612.37438)
- [Roll-JEPA 项目主页（含注意力图与真机视频）](https://teee000.github.io/Roll-JEPA/)
- [Roll-JEPA GitHub 仓库与 LIBERO 复现指南](https://github.com/teee000/Roll-JEPA)
