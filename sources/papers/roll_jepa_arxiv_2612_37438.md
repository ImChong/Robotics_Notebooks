# Roll-JEPA: Compressing the World Without Losing Control

> 来源归档（paper；本条是原论文核对笔记，不转存论文全文）

- **标题：** Roll-JEPA: Compressing the World Without Losing Control
- **作者：** Fan Yang¹, Yuting Su¹, Yuncheng You¹, Zesen Gan², Fugui Fan¹, Ningyuan Zhao¹, Xiaobo Wang³, Peiguang Jing¹*
- **机构：** ¹ 天津大学（Tianjin University）、² 香港科技大学（HKUST）、³ 深圳理工大学（Shenzhen University of Advanced Technology, SUAT）
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2612.37438>
- **PDF：** <https://arxiv.org/pdf/2612.37438>
- **HTML：** <https://arxiv.org/html/2612.37438v1>
- **DOI：** <https://doi.org/10.48550/arXiv.2612.37438>
- **项目页：** <https://teee000.github.io/Roll-JEPA/>
- **官方代码：** <https://github.com/teee000/Roll-JEPA>
- **数据与渲染工具：** <https://modelscope.cn/models/yangfan97/roll_jepa_libero/files>
- **版本：** arXiv:2612.37438v1 [cs.RO]（提交于 2026-12-22 16:38:50 UTC，CC BY 4.0，共 25 页）
- **入库日期：** 2026-12-24
- **核对范围：** 通读 arXiv:2612.37438v1 PDF 全文 25 页（含 §1–§6 正文、全部图表 Table 1–9 / Fig. 1–8、附录 A 补充实验与 Table 10–14、附录 B–C Proposition 1 与 Proposition 2 完整证明），并交叉核对项目主页、GitHub 仓库源码与 ModelScope 文件清单。
- **通读：** 已完成
- **一句话说明：** 轻量级端到端 JEPA 操作策略，通过共享编码器、双端动作监督与时间分解潜空间滚动预测，在无目标网络、无 stop-gradient、无显式防坍缩正则的条件下实现隐式表征压缩（23–28M 参数，单张 RTX 5090 训练）。

## 核心方法与理论摘要

1. **三模块极简结构：** 共享视觉编码器 $E_\theta$（主实验为 ImageNet 预训练 ResNet-18 + 自注意力 adapter，消融另测从零训练 ViT-S）、共享动作头 $\pi_\phi$（3 层 1024 宽 MLP，默认输出长度 $h$ 的动作块；可选 Transformer 头或 conditional flow matching 速度场损失）与共享潜空间预测器 $P_\psi$（3 层 1024 宽 MLP，推理时移除）。
2. **双时间步动作监督：** 对同一条示范轨迹采样 $(o_t, o_{t+h})$，分别编码为 $z_t, z_{t+h}$；共享动作头同时由 $z_t$ 预测 $A_t$、由 $z_{t+h}$ 预测 $A_{t+h}$。未来端观测直接获得动作监督梯度，抑制单纯预测未来导致的表征坍缩。
3. **时间分解潜空间预测（BPTT）：** 将 $h = nk$ 步专家动作切为 $n$ 个长度 $k$ 的动作块 $B_i$，从 $u_0 = z_t$ 起递推 $u_{i+1} = P_\psi(u_i, B_i)$（默认 $n=4, k=4$），仅在终点用均方误差 $\mathcal{L}_{\text{future}} = \frac{1}{d}\|\hat{z}_{t+h} - z_{t+h}\|_2^2$ 监督，梯度经 BPTT 穿过全部滚动步并同时回传至 $z_t$ 与 $z_{t+h}$（**无 EMA / 冻结目标编码器 / stop-gradient**）。
4. **联合损失：** $\mathcal{L} = \ell_t + \lambda_{\text{next}} \ell_{t+h} + \lambda_{\text{future}} \mathcal{L}_{\text{future}}$，默认 $\lambda_{\text{next}} = \lambda_{\text{future}} = 1$；掩码排除填充动作与无效未来帧。
5. **理论结果（§4 & 附录 B–C）：**
   - **Proposition 1：** 固定编码器并移除正交基方向 $i$ 时，保留方向 $i$ 严格降低最优联合风险当且仅当 $g_i > \lambda_{\text{future}}\delta_i$；若存在可行模型满足 $A_{\text{ctx}} - A > \lambda_{\text{future}} P$，则常量视觉编码器严格次优（仅刻画目标函数全局最优，不保证梯度下降必然抵达）。
   - **Proposition 2：** 若未来动作前缀存在正视觉优势 $\Delta > 0$、动作头在固定上下文下对潜向量 $L$-Lipschitz 且至少 $\kappa \in (0,1]$ 比例的渲染外观方差 $V_{\text{nuis}}$ 不可预测，则 $V_{\text{nuis}} \le P/\kappa$、$V \ge \Delta^2/L^2$、干扰方差占比 $V_{\text{nuis}}/V \le L^2 P/(\kappa \Delta^2)$；附录 C 进一步给出动作敏感度与低维子空间外方差/有效秩上界。

## 关键实验结果（论文报告；非本仓库复现实测）

| 基准 | 设置与规模 | Roll-JEPA 参数 | Roll-JEPA 结果 | 关键对照（参数） |
|---|---|---:|---|---|
| LIBERO（40 任务，2,000 回合） | base / +Aug.（腕部相机 + 本体 + task ID） | 23M（推理 ~20M） | 96.7% / **97.3%** | VLA-JEPA 97.2% (2B), π₀.₅ 96.9% (3.3B), Cosmos-Policy 98.5% (2B) |
| LIBERO-Plus（10,030 扰动实例） | 同一 LIBERO 检查点零微调评测 | 23M | 79.0% / **86.1%** | π₀.₅ 85.7% (3.3B), Cosmos-Policy 82.2% (2B), ABot-M0 80.5% (4.2B) |
| Meta-World MT50 | 50 任务，双视角 `corner`+`behindGripper` | 28M | 91.7% (按任务) / 88.8% (按难度档) | Evo-World 91.8% / 91.1% (870M), FabriVLA 92.0% / 90.0% (880M) |
| RoboTwin 2.0（50 双臂任务） | CR2C / CR2R（50 clean + 500 rand/任务，单头相机 320×240） | 26M | **86.3% / 83.7%**（见下方差异记录） | ABot-M0 86.1% / 85.1% (4.2B), Fast-WAM 91.9% / 91.8% (64 GPUs) |
| DexJoCo（6 单臂灵巧任务） | rand-obj，头+腕双视角 224×224，各 50 回合 | 28M | **64.3%**（193/300） | π₀.₅ 复测 63.7% (3.3B), AFCE 62.3% |
| 真机 AgileX PiPER（2 任务×50 回合） | Lightning 插头（600 示范）/ 9 mm 木块叠放（400 示范），30 Hz 异步 + B 样条平滑 | — | 68.0% / 76.0%，均 **72.0%** | 无未来预测损失：58.0% / 64.0%，均 61.0%（+11.0 pp） |

### 关键消融与表征分析

- **目标梯度必要性（Table 7，ResNet-18）：** 在未来预测损失中仅对 $z_{t+h}$ 执行 stop-gradient，LIBERO 从 96.7% 降至 94.1%，LIBERO-Plus 从 79.0% 降至 **69.9%**（接近无未来损失的 69.1%；净增益从 +994 回合跌至 +76 回合）。
- **独立增强（Table 7，ResNet-18）：** 对当前与未来帧独立施加高斯噪声/亮度/对比度/饱和度增强，epoch 44 下 LIBERO-Plus 79.0%→83.2%（背景+光照贡献 366/420），epoch 48 达 86.1%。
- **骨干与预训练（Table 6，LIBERO）：** 从零训练 ViT 93.85%、从零训练 ResNet-18 93.50%、冻结 ImageNet ResNet-18 92.95%、解冻微调 ImageNet ResNet-18 **96.70%**。
- **视觉扰动敏感度（Fig. 5–6，48 物理状态）：** 未来预测令表征漂移下降 91.8–93.3%；相对无未来预测，误差增量 $\Delta\text{GT}$ 在高斯噪声/对比度/新背景上分别降低 16.6% / 25.3% / 21.0%（95% bootstrap 置信区间不含 0）。新背景上 Roll-JEPA 干净输入误差略高（0.0325 vs 0.0262），但新背景误差更低（0.1331 vs 0.1535）。
- **有效秩与闭环 PCA（§5.5–5.7、Table 8–9）：**
  - ResNet-18 从零训练随 $\lambda_{\text{future}}$ 从 0.5 增至 8，有效秩 $r_{\text{eff}}$ 从 146.9 降至 54.9，$D_{90}$ 从 19 降至 5，LIBERO 成功率 92.3%→91.7%。
  - ViT 从零训练（epoch 36/40/44 均值）下，4×4 未来预测将特征协方差有效秩从 234.28 降至 49.85（-79%），成功率 88.78%→92.95%（+4.17 pp；LIBERO-10 +12.87 pp，其中两项摩卡壶任务贡献 4×4 相对 1×16 的 53/64 净增）。
  - epoch 44 的 120 回合闭环 PCA 干预：仅保留 384 维 token 的前 32 主成分并重建输入冻结动作头，无未来损失从 103/120（85.83%）跌至 73/120（60.83%），而 Roll-JEPA 4×4 从 108/120（90.00%）升至 **113/120（94.17%）**（95% 区间包含 0）；但将均值替换最敏感的 38 个通道会使 4×4 从 108 跌至 67/120。

## 版本与文本差异核查

1. **RoboTwin 2.0 随机场景（CR2R）数字不一致：** arXiv v1 摘要写 `86.3%/83.2%`，但正文 Fig. 1、Table 3、附录 Table 14（50 任务逐项平均）、项目主页与 GitHub README 均写 **`86.3% / 83.7%`**。
2. **LIBERO adapter 层数不一致：** 论文 §5.1 写 "four layers on LIBERO and three on MT50"，开源配置 `configs/libero_unfreeze30_roll_jepa.yaml` 实际为 `adapter.depth: 3`（仓库 README 代码指南亦写 "three adapter layers in the public YAML"）。
3. **作者上标差异：** PDF 首页标明 `Fugui Fan¹`（天津大学），项目主页与 GitHub README 遗漏了该上标。
4. **标题演化：** 仓库早期归档标题为 *Temporally Factorized Latent Prediction for Robot Manipulation*，arXiv v1 与当前主页/README 已统一为 *Compressing the World Without Losing Control*。

## 对 wiki 的映射

- [Roll-JEPA 统一论文实体](../../wiki/entities/paper-roll-jepa.md)
- [项目页归档](../sites/roll-jepa.md)
- [官方源码归档](../repos/roll-jepa.md)
