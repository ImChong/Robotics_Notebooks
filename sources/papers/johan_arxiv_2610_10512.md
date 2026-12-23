# JoHan: Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery（arXiv:2610.10512v1）

- **标题：** Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery
- **作者：** Chen Xu, Yunqi Li, Binbin Huang, Brent Yi, Shenghua Gao, Yi Ma
- **机构（原文署名）：** The University of Hong Kong（香港大学）、UC Berkeley（加州大学伯克利分校）
- **版本与日期：** arXiv:2610.10512v1，[Submitted on 7 Oct 2026]（2026-10-07T17:52:23Z）；截至 2026-12-23 arXiv 历史仅见 `v1`，无后续修订版
- **分类与篇幅：** `cs.CV`；20 pages, 6 figures
- **论文链接：** <https://arxiv.org/abs/2610.10512>（[v1 HTML 全文](https://arxiv.org/html/2610.10512v1)）
- **项目页：** <https://hypnosxc.github.io/JoHan-project/>（归档见 [`sources/sites/johan-project.md`](../sites/johan-project.md)）
- **代码仓库：** <https://github.com/HypnosXC/JoHan>（归档见 [`sources/repos/johan.md`](../repos/johan.md)）
- **模型权重：** <https://huggingface.co/HypnosXC/JoHan_pretrained>（ViT-H/512，step 145,000 RAW）
- **开源状态：** **部分开源**（已发布 ViT-H/512 推理代码、YAML 配置与配对 RAW 权重；训练代码、EMA 权重、bbox refiner 权重、训练数据与相机轨迹/SLAM 模块未随此版本发布；外部资产 DINOv3 代码、WiLoR 检测器与 MANO 需按各自许可自行获取）
- **核对范围：** 已通读 arXiv:2610.10512v1 HTML 全文（§1 引言与相关工作、§2 方法论公式 1–10、§3 实验与消融 Table 1–4、§4 结论、AI Usage Statement、Appendix A.1 实现与 Algorithm 1–2 / Table 5、A.2 定性说明、A.3 数据预处理、A.4 评测协议、A.5 Bbox Refiner Table 6、A.6 真值框 HOT3D Table 7）；并对照项目页、GitHub 推理代码与 Hugging Face 模型卡核实了发布版与论文主表的配置差异。
- **通读：** 已完成

> **机构核对备注：** 外部任务说明提及「忆生科技」，但核对 arXiv:2610.10512v1 原文 Affiliation、官方项目页及 GitHub README 后，一手来源均仅署名 **The University of Hong Kong** 与 **UC Berkeley**，未出现「忆生科技」。归档与 wiki 按一手原文记录。

## 摘要与核心动机

单目视频 3D 手部运动恢复长期受自遮挡、手物遮挡和快速运动模糊影响。现有确定性方法（HaMeR、WiLoR、Deformer、HaWoR）只输出单一估计；现有生成式方法（HMP、Dyn-HaMR、UniHand、HandFlow）仍依赖外部逐帧姿态估计作为条件或优化初值，2D 轨迹本身也缺乏动态建模。

**JoHan** 提出统一的**视频条件联合 2D–3D 流匹配（flow matching）**框架：无需预训练逐帧姿态估计器，从头联合训练两个时空生成器，在全帧 DINOv3 视频特征与二值手部掩码条件下，同步生成局部 2D 关节轨迹（含可见性概率）与局部 3D MANO 姿态/形状序列；每个流步通过 **2D-Guided Fusion** 将当前 2D 干净预测加权注入 3D 分支，再结合归一化重投影一致性损失监督；推理末用 **PnP** 对齐局部 3D 关节与恢复到像素坐标的 2D 关节，求解相机坐标系下的全局旋转与平移。

## 关键公式与方法要素

- **局部 3D 状态：** $x_t^{\mathrm{3D}}=(\theta_t, \beta_t)$，由 MANO 映射得局部 21 关节 $J_t=\mathcal{J}(\theta_t,\beta_t)\in\mathbb{R}^{21\times 3}$，解耦全局位姿 $(R_t,\Gamma_t)$。
- **局部 2D 状态：** 按帧逐轴 min-max 归一化至 $[-1,1]^{21\times 2}$ 的 $u_t=\operatorname{Norm}(q_t;\ell_t,r_t)$ 及可见性标签 $v_t\in\{0,1\}^{21}$（预测概率 $\hat c_t$）。
- **联合流插值（Eq. 2）：** $X_s^d = s X^d + (1-s)\epsilon^d$，$d\in\{\mathrm{2D},\mathrm{3D}\}$，共享生成时间 $s\in[0,1]$ 与独立高斯噪声；训练采样 $s=\operatorname{sigmoid}(\xi),\ \xi\sim\mathcal{N}(0,1)$；推理使用 10 步正弦调度 $s_i=\sin(\frac{\pi i}{2N}),\ N=10$ 与共享欧拉更新。
- **2D-Guided Fusion（Eq. 5）：** $G_{t,j,s}=\hat c_{t,j,s}\,E_{\mathrm{2D}}(\gamma(\hat u_{t,j,s}))$，经傅里叶编码与 MLP 并由可见性概率加权；与对应 MANO 关节 noisy pose 拼接后投为 token（手腕与指尖引导特征同时贡献给 shape token）。
- **联合损失（Eq. 6–9）：** $\mathcal{L}=\mathbb{E}[\mathcal{L}_{\mathrm{2D}}+\mathcal{L}_{\mathrm{3D}}+\lambda_{\mathrm{reproj}}\mathcal{L}_{\mathrm{reproj}}]$；权重 $\lambda_c=\lambda_\theta=\lambda_{\mathrm{reproj}}=1,\ \lambda_\beta=0.1,\ \lambda_J=100$。重投影损失在真值框归一化坐标系下双向反传至 2D 与 3D 分支。
- **全局恢复（Eq. 10）：** 论文版使用轻量 bbox refiner 修正检测框尺度和中心并经 Kalman 滤波平滑，将 $\hat u$ 还原为像素坐标 $\hat q$，以腕部去中心化的 $\hat J_t - \hat o_t$ 做 PnP 得 $(\hat R_t, \hat{\bm\tau}_t)$，最终 $\hat\Gamma_t = \hat{\bm\tau}_t - \hat o_t$。

## 论文主实验配置（A.1 / A.3 / A.4）

- **训练数据集（6 个）：** InterHand2.6M、DexYCB、ARCTIC（egocentric 与 external 分开处理）、HO3Dv3、Re:InterHand、HOT3D（排除留出测试视频；HOT3D 使用 HaWoR 留出的 27 段 Aria 录屏，去重后主评测选 25 段共 333 个 clips / 42,990 右手帧）。
- **主模型配置：** DINOv3 ViT-L/16，全帧输入 `256×256`（patch grid `16×16×1024`），clip 最长 128 帧（步长 16，丢弃 `<32` 帧），token 维度 `D=384`，2D 分支 4 层 / 3D 分支 6 层时空块（4 heads，FFN 384 / 1536），AdaLN-Zero，RoPE。
- **训练超参：** 32 GPUs，300,000 次迭代，有效 batch size 256（每卡 2 clips × 4 梯度累积），AdamW（$\eta_{\mathrm{gen}}=2\times10^{-4},\ \eta_{\mathrm{vis}}=2\times10^{-5}$，warmup 1,000），EMA 衰减 $\rho=0.9999$，逐帧 hand-mask dropout 概率 `0.3`。

## 关键定量结果

- **HO3Dv2（Table 1a，3D mm / 2D px@256）：** PA-MPJPE **7.4**、PA-MPVPE **7.5**、AUCJ **0.851**、F@5 **0.648**、F@15 **0.983**、Err2D **3.92 px**（对比 WiLoR 7.5 / 7.7 / 6.37 px；HaMeR 7.7 / 7.9 / 6.51 px）。
- **HO3Dv3（Table 1b）：** PA-MPJPE **7.0**、PA-MPVPE **6.9**、MPJPE **32.8**、AUCJ **0.859**、F@5 **0.650**、F@15 **0.984**、Err2D **4.19 px**（WiLoR MPJPE 53.5 / HaMeR 54.7）。
- **HOT3D-Clips（Table 2，含 HaWoR 相机运动估计模块）：** PA-MPJPE **4.75 mm**、W-MPJPE **55.05 mm**、WA-MPJPE **20.36 mm**、AccEr **2.69 m/s²**（对比 HaWoR 6.05 / 57.18 / 17.76 / 7.14，PA-MPJPE 降 21.5%、AccEr 降 62.3%；对比 HandFlow 5.49 / 43.00 / 16.17 / 4.18；UniHand 4.76 / 63.97 / 25.24 / 4.93）。注：原文 HTML 正文此处误将 Table 2 写作 "Table 3"。
- **推理效率（Table 3，128 帧 HOT3D，单卡 H200）：** 参数量 **351M**（WiLoR 630M / HaMeR 670M / HaWoR 698M），总耗时 **2.03 s**（检测 0.34 s + 恢复 1.69 s），仅为 WiLoR（7.52 s）的 27.0%、HaWoR（9.35 s）的 21.7%、HaMeR（57.70 s）的 3.5%（不含共享的相机运动估计耗时）。
- **消融（Table 4，HO3Dv3，ViT-B/16）：** 完整模型 PA-MPJPE **7.8 mm** / Err2D **5.21 px**；去重投影损失 8.2 / 5.96；改为手部裁剪输入 8.9 / 15.68；去手掩码 8.0 / 7.8；纯 3D 生成 8.9；纯 2D 生成 Err2D 5.64；分阶段 GT 2D 条件训练 12.89；加噪 teacher forcing 9.49。
- **Bbox Refiner 消融（Table 6，HOT3D 42,990 帧）：** 加 refiner 后 PA-MPJPE 5.20 → **4.75 mm**、MPJPE 46.05 → **33.84 mm**、W-MPJPE 78.37 → **55.05 mm**、WA-MPJPE 26.86 → **20.36 mm**、AccEr 3.42 → **2.69 m/s²**、Err2D 5.18 → **3.27 px**。
- **真值框 HOT3D（Table 7，100 帧片段）：** PA-MPJPE **4.70 mm**、W-MPJPE **45.78 mm**、WA-MPJPE **14.89 mm**、AccEr **3.34 m/s²**（HaWoR 5.47 / 42.95 / 13.43 / 5.13）。

## 局限与声明（原文核对）

- **世界系轨迹仍略逊最优：** HOT3D 主表中 W-MPJPE（55.05 mm）和 WA-MPJPE（20.36 mm）落后于 HandFlow（43.00 / 16.17 mm），作者明确归因于 JoHan 专注局部运动建模、通过 PnP 相机系结果叠加外部相机轨迹得到世界系运动，未直接学习世界系轨迹。
- **AI 使用声明：** 论文包含 AI Usage Statement，说明使用了生成式 AI 辅助语言润色、图表准备与部分组件代码实现/运行，实验结果均在作者监督下实际运行获得。

## 对 wiki 的映射

- 独立论文实体页：[`wiki/entities/paper-johan.md`](../../wiki/entities/paper-johan.md)
- 关联方法/数据/对比页：[`wiki/methods/wilor.md`](../../wiki/methods/wilor.md)、[`wiki/concepts/mano.md`](../../wiki/concepts/mano.md)、[`wiki/entities/dataset-hot3d.md`](../../wiki/entities/dataset-hot3d.md)、[`wiki/entities/dataset-ho-3d.md`](../../wiki/entities/dataset-ho-3d.md)、[`wiki/entities/paper-dreamhand.md`](../../wiki/entities/paper-dreamhand.md)、[`wiki/entities/paper-mint-ego-world-space-camera-hand-motion.md`](../../wiki/entities/paper-mint-ego-world-space-camera-hand-motion.md)
- 纵深路线挂载：[`roadmap/depth-motion-retargeting.md`](../../roadmap/depth-motion-retargeting.md) Stage 2（上游 3D 手部运动恢复数据源）
