# Cross-Hand Latent Representation for Vision-Language-Action Models（arXiv:2603.10158）

- **标题：** Cross-Hand Latent Representation for Vision-Language-Action Models（XL-VLA / DexLatent）
- **作者：** Guangqi Jiang\*, Yutong Liang\*, Jianglong Ye, Jia-Yang Huang, Changwei Jing, Rocky Duan, Pieter Abbeel, Xiaolong Wang†, Xueyan Zou†
- **机构：** 加州大学圣迭戈分校（UC San Diego）、亚马逊 FAR（Amazon FAR）、加州大学伯克利分校（UC Berkeley）
- **发表：** CVPR 2026 Highlight（仓库 README 与描述确认 `2026.02.22` 录用、`2026.04.08` 选为 Highlight；arXiv:2603.10158v1，2026-03-10）
- **原始链接：**
  - arXiv 摘要：<https://arxiv.org/abs/2603.10158>
  - HTML 全文：<https://arxiv.org/html/2603.10158>
  - 项目页：<https://xl-vla.github.io>
  - 官方潜空间代码：<https://github.com/EmptyBlueBox/DexLatent>
  - HF 数据集入口（核查返回 401）：<https://huggingface.co/datasets/GqJiang/XL-VLA>
- **入库日期：** 2026-12-30
- **通读：** 已完成
- **核对范围：** 通读 `https://arxiv.org/html/2603.10158` 全文（Abstract、§1–§5、Appendix 6.1–6.4 含 Table 1–6）、项目页 `https://xl-vla.github.io`、GitHub `EmptyBlueBox/DexLatent` 的 `README.md` 与 `HandLatent/{train,infer,model}.py` 及 HF 数据集 HTTP 状态核查；未在本地运行或真机复现。

## 论文核心要点（v1 原文核对）

1. **核心机制（§3）：** 基于多头 VAE 式轻量 MLP 自编码器，为每只灵巧手 `h` 配置编码器 `E_h` 与解码器 `D_h`，无需配对示教数据或 IK——仅在各手关节限位内**随机采样关节位形**进行自监督联合训练。总损失 `L_latent = L_1 + L_2 + β L_3`：
   - `L_1`：各手关节角 MSE 自重构损失；
   - `L_2`：基于**可微正运动学（FK）**的跨手捏合几何对齐损失（对齐拇指–其余四指指尖位移向量的距离与余弦方向，权重 `w = exp(-λ_dis^exp * ||δ||)` 强调紧捏合；Paxini 4 指手忽略小指对），超参 `λ_dis=2000.0`、`λ_dir=5.0`、`λ_dis^exp=12.0`、`β=1e-5`；
   - `L_3`：标准高斯先验 KL 正则。
   最终配置为隐层 `128→64`、潜维 `32`（`H_64^{128→64}`、`L_32`）。
2. **接入 VLA（§3.1）：** 沿用 π₀（PaliGemma 骨干 + 动作专家），冻结预训练好的 `{E_h, D_h}`；用 `E_h` 编码上一 64 帧（20 Hz = 3.2 s）绝对关节位姿块替换原 state tokens，预测下一潜动作块 `ẑ_{t+1}` 后由 `D_h` 解码回目标手关节指令。**手型身份 `h` 仅用于选择 E/D，不作为显式 token 输入 VLA 骨干**。
3. **数据集与硬件（§4）：** 10 项双手桌面操作任务（PF/SC/SoC/HB/RL/PS/RB/PuS/PoS/PC）× 4 只灵巧手（Ability 12/6、Inspire 12/6、X-Hand1 12、Paxini DexH13 4指 16/3，均配 7-DoF 双 xArm）× 50 条遥操/任务 = 2,000 条示范（~2M state-action pairs）；另有 Unitree G1 + Inspire + MANUS 手套 4 任务跨机体共训评测。单张前置 RealSense L515（960×540 → 320×240 → 224×224）。
4. **训练开销（§4 & Appendix 6.3）：** 8×NVIDIA H100 80 GB，BS=128，60K steps，单个多任务策略约 10 h。
5. **实验结果（Table 2、Table 4、Table 6）：**
   - **跨手联合训练（Table 2，每任务 10 次试验）：** π₀ 基线均值 Ability 0.37 / Inspire 0.27 / Paxini 0.35 / XHand 0.29（总均值 **0.32**）；**XL-VLA** Ability 0.73 / Inspire 0.68 / Paxini 0.78 / XHand 0.70（总均值 **0.72，+40 个百分点**）。*注：原文 §4.1 正文将 “0.55 to 0.90 (+0.35)” 误写为全表均值，实际对应 Table 2 的 PC 单列均值。*
   - **G1 跨机器人共训（Table 6）：** xArm+G1 共训，4 任务均值 π₀ 0.525 → **XL-VLA 0.825**（+57% 相对提升）。
   - **Latent Replay 对比 LAD（Table 4）：** Ability+Inspire 0.60 → **0.82**；Paxini+XHand 0.61 → **0.81**（完全无监督对齐）。
   - **零样本未见手–任务组合（Fig. 4）：** 在留出任务上全程不低于 `π₀+RT`（仅 XHand 训练再运动学重定向）基线。
   - **消融（Table 5）：** 去掉 `L_1` 重构误差飙升（5.476→61.672）；去掉 `L_2` 跨手方向误差飙升（11.857→62.733 / 10.492→71.765）；过大潜维（`L_128`）会削弱跨手不变性。

## 对 wiki 的映射

- 主实体页：[XL-VLA](../../wiki/entities/paper-xl-vla.md)
- 官方项目页归档：[xl-vla.md](../sites/xl-vla.md)
- 官方仓库归档：[dexlatent.md](../repos/dexlatent.md)
- 线索来源：[wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md](../blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md)
