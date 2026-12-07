- **核对范围：** 通读 arXiv:2607.06559v2 HTML 全文（Abstract、§1–§5、Limitation、Appendix A–F.1），并核对官方仓库 alibaba-damo-academy/RynnWorld-4D@2c74853 的 README 与训练/推理/部署脚本
- **通读：** 已完成

# RynnWorld-4D: 4D Embodied World Models for Robotic Manipulation（arXiv:2607.06559）

> 来源归档（ingest）

- **标题：** RynnWorld-4D: 4D Embodied World Models for Robotic Manipulation
- **缩写：** **RynnWorld-4D** / **RynnWorld-4D-Policy** / **RGB-DF**
- **类型：** paper / world-model / 4d-world-model / robotic-manipulation / bimanual-dexterous
- **arXiv：** <https://arxiv.org/abs/2607.06559>（v2：2026-09-29；HTML：<https://arxiv.org/html/2607.06559>；PDF：<https://arxiv.org/pdf/2607.06559>）
- **项目页：** <https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io>
- **代码：** <https://github.com/alibaba-damo-academy/RynnWorld-4D>（Apache-2.0）
- **权重：** Hugging Face <https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-4D>；ModelScope <https://www.modelscope.cn/models/DAMO_Academy/RynnWorld-4D>
- **作者与机构：** Haoyu Zhao, Xingyue Zhao, Siteng Huang, Xin Li, Deli Zhao, Zhongyu Li（Hong Kong Embodied AI Lab、CUHK、Hupan Lab、DAMO Academy Alibaba Group）
- **入库日期：** 2026-12-07
- **一句话说明：** 提出同步预测 **RGB + Depth + Optical Flow（RGB-DF）** 的投影 4D 世界模型 **RynnWorld-4D**（基于 30 层 Wan2.2-TI2V-5B 扩展三分支 DiT + 10 个 Joint Cross-Modal Attention + 帧级 3D RoPE）及 **2.544 亿帧**伪标注数据集 **Rynn4DDataset 1.0**；下游 **RynnWorld-4D-Policy** 以单次前向（$t{=}500$ 提取第 15 层三分支隐状态）经 Flow Former 与 4 步 Euler ODE 流匹配头输出 54-DoF 动作块，在双臂灵巧手真机 6 任务上实现约 9 Hz 闭环控制。

## 摘录 1：问题定义与 RGB-DF 投影 4D 表征（§1, §3.2）

- **痛点：** 2D 视频世界模型停留在像素投影空间，缺乏显式 3D 结构与跨帧运动；而 NeRF / 3DGS 优化或重建路线多依赖多视角、特定场景或物体级设定，难以直接继承大规模视频扩散先验。
- **RGB-DF 与 3D 场景流反投影：** 对同步生成的深度 $D_t$ 与光流 $\mathbf{f}_{opt}=[\Delta u, \Delta v]^\top$，在针孔相机模型 $\mathbf{K}$ 下可还原 3D 点云 $\mathbf{P}_t = D_t(u,v)\cdot \mathbf{K}^{-1}\mathbf{p}_t$ 与跨帧 3D 点 $\mathbf{P}_{t+1}=D_{t+1}(u+\Delta u, v+\Delta v)\cdot \mathbf{K}^{-1}(\mathbf{p}_t+[\Delta u,\Delta v,0]^\top)$，得到逐点度量 3D 场景流 $\mathbf{f}_{3D}=\mathbf{P}_{t+1}-\mathbf{P}_t$；并用深度梯度阈值 $\|\nabla D\| > \tau$ 滤除深度不连续边缘伪影。
- **表征接近动作空间的验证（Appendix F, Table 6）：** 在 LARYBench（CALVIN、VLABench、RoboCOIN、AgiBot-Beta）冻结 ResNet-18 线性/MLP 动作回归探针中，输入通道从 RGB（6 ch）→ RGB-D（8 ch）→ RGB-DF（10 ch）的平均验证 MSE 依次为 **0.28 → 0.26 → 0.22**，四数据集全部单调下降。

## 摘录 2：Rynn4DDataset 1.0 数据管线（§3.1）

- **数据规模与构成：** 超过 **2.544 亿（254.4M+）帧** 混合视频，覆盖第一视角人类操作（Epic-Kitchens、EgoVid）与机器人操作（RoboMIND、RDT-1B、Galaxea、RoboCoin、AgiBot）。
- **三路伪标注流水线：**
  1. **视频描述：** Qwen3-VL 对 1 FPS 采样的 5 秒切片生成结构化段落级文本（max 512 tokens, temperature 0.7）。
  2. **光流标注：** DPFlow 在原生分辨率顺序计算稠密光流，按 Middlebury 色轮编码保存为 25 FPS MP4（Appendix F.1 注明颜色空间非度量空间，仅用于复用 RGB 视频 VAE 与编解码；所有定量 AEPE 指标均反解码回二维位移矢量后计算）。
  3. **深度标注：** Depth Anything 3（`DA3NESTED-GIANT-LARGE-1.1`）以 30 FPS、短边上限 392 px 推理，双线性上采样回原分辨率，裁剪到全局范围 $[0.0, 5.0]\text{ m}$ 后量化为 8-bit 灰度图 $\lfloor d/d_{\max}\times 255\rfloor$ 并存为 RGB 视频。

## 摘录 3：RynnWorld-4D 架构与三阶段训练（§3.3, §4.1.1, Table 2）

- **三分支 DiT：** 基于 **Wan 2.2-TI2V-5B**（30 层 DiT，隐藏维 $d{=}3072$，FFN 维 $14{,}336$，因果 VAE 时间压缩 $4\times$：$81\times 480\times 640 \to T{=}21$ 潜帧），扩展为 RGB / Depth / Flow 独立分支；文本交叉注意力 K/V 在三分支间共享。
- **Joint Cross-Modal Attention（JA）：** 每 3 层（层 $0,3,6,\dots,27$，共 10 个）在分支自注意力后插入 JA 模块：加零初始化模态嵌入 $\bm{e}^m$ 与分支专属 $\operatorname{LN}^m$；每分支产出一组 Q 与一份共享的 K/V（参数开销从 $18d^2$ 降至 $12d^2$/block）；将 token 重排为 $[B\cdot T, S, d]$ 施加**帧内掩码 + 3D RoPE**，仅查询互补模态 $j\neq m$。
- **防鞍点死锁门控：** 不同于 ControlNet 双零初始化，采用零初始化 $\operatorname{OutProj}_l^m \equiv 0$ 搭配初始化为 $1$ 的可学习标量门 $\tanh(g_l^m)$：$\hat{\bm{z}}_l^m = \bm{z}_l^m + \tanh(g_l^m)\cdot \operatorname{OutProj}_l^m(\bm{A}_l^m)$，保证热启同时避免门控梯度为零。
- **三阶段课程与共享噪声 Flow Matching：**
  - **Stage 1（Modality Adaptation）：** 关闭 JA，三分支独立 SFT（$\text{lr}=2\times 10^{-5}$，warmup 500，$\lambda_{\text{flow}}=0.5$）。
  - **Stage 2（Frozen-Backbone JA）：** 冻结主干，仅训 10 个 JA + 模态嵌入（$\text{lr}=5\times 10^{-5}$，warmup 200，$\lambda_{\text{flow}}=1.0$，Branch Dropout $p_{\text{drop}}=0.2$）。
  - **Stage 3（Full-Parameter Joint SFT）：** 全参联合微调（$\text{lr}=1\times 10^{-5}$，warmup 500，$\lambda_{\text{flow}}=1.0$，Branch Dropout $p_{\text{drop}}=0.1$）。
  - **Branch Dropout 与共享噪声：** 仅随机对 $\{\text{depth}, \text{flow}\}$ 的 $[1{:}]$ 帧置纯高斯噪声，RGB 分支从不丢弃以作外观锚点；三分支共享同一高斯噪声 $\bm{\epsilon}^{\text{rgb}}=\bm{\epsilon}^{\text{depth}}=\bm{\epsilon}^{\text{flow}}$，第一帧为干净条件潜变量（真 RGB、真深度、零光流）不计入损失。

## 摘录 4：RynnWorld-4D-Policy 与延迟分解（§3.4, §3.5, §4.1.2, Table 1）

- **单步特征抽取：** 冻结 RynnWorld-4D，在扩散时间步 $t{=}500$ 单次前向截取第 15 层三分支隐状态并沿通道拼接为 $F_p \in \mathbb{R}^{B\times T\times 3C\times H\times W}$（$3\times 3072 = 9216$）。
- **Flow Former 与动作头：** 帧级空间交叉注意力 + 时间自注意力压缩时空特征为 $\bm{Q}^{\prime\prime}$；配合文本嵌入 $l_{\text{emb}}$ 与当前本体状态 $p_0$（54-DoF），以条件流匹配头经 **4 步 Euler ODE** 采样生成长度为 $K{=}10$ 的 54-DoF 动作块。策略训练采用 AdamW（$\text{lr}=1\times 10^{-4}$，$\beta=(0.9,0.9)$，weight decay 0.05，tri-stage 调度 2% warmup / 8% hold / 90% cosine decay 至 $10^{-6}\times$ peak，100 epochs，per-GPU batch 1）。
- **RTX 5090（FP8 + FA3）延迟分解（Table 1）：** DA3 深度估计 **85 ms（7.7%）** + VAE 编码与潜变量准备 **18 ms（1.6%）** + RynnWorld-4D 主干 **990 ms（89.5%）** + Reshape/Concat **1 ms（0.1%）** + Flow Former **4 ms（0.4%）** + Action Head **8 ms（0.7%）** = **1,106 ms**（规划频率 ~0.9 Hz，配 50 Hz 顺序执行 $K{=}10$ 动作块实现 **~9 Hz** 等效闭环控制）。

## 摘录 5：实验结果与消融（§4.2–§4.4, Table 3–5, Appendix A）

- **4D 世界建模（Table 4，50 条 held-out 视频）：** RynnWorld-4D 达到 IQ **0.635**、MS **0.995**、SC **0.957**、Subj. **0.992**、SSIM **0.754**、PSNR **17.85**、LPIPS **0.269**、AbsRel **0.310**、$\delta_1$ **0.610**、AEPE **0.170**；几何 $\delta_1$ 约为 4DNeX（0.327）与 TesserAct（0.279）的约两倍。消融显示去掉 JA（Independent Branches：AbsRel 0.737 / $\delta_1$ 0.245 / AEPE 0.247）、去掉 Stage 1（$\delta_1$ 0.479）、去掉 4D 预训练（AEPE 飙升至 0.729）、去掉 JA 中 3D RoPE（$\delta_1$ 0.450）或共享 FFN（AbsRel 0.580 / $\delta_1$ 0.380）均显著退化。
- **真机操作平台（Appendix A）：** TIANJI M6 双 7-DoF 机械臂 + 双 20-DoF WUJI 灵巧手（共 **54-DoF**）+ 第一视角 RealSense D435i；遥操作采数使用 5 个 HTC Vive tracker（Pinocchio IK + Ruckig 200 Hz 平滑）与 Manus 数据手套（21 点 MediaPipe 重定向），策略与 500 Hz 底层间通过 LCM 通信（18–30 ms 延迟）。共采 2,400 条用于 RynnWorld-4D，每任务固定 200 条（总 1,200 条）用于 RynnWorld-4D-Policy（Table 3）。
- **真机六任务成功率（Table 5，35 trials / 120s 上限）：** RynnWorld-4D-Policy 在 Dual Picking **94.29%**、Block Pushing **97.14%**、Hand-over **28.57%**、Bimanual Lifting **97.14%**、Lid Placement **65.71%**、Bowl Stacking **65.71%** 全面领先 DP、$\pi_0$、$\pi_{0.5}$、VPP、Mimic-Video 及同解码头的 TesserAct\*（Hand-over 17.14%）、Wan-2.2-TI2V-5B\*（Hand-over 14.29%）；ResNet-18 替代 4D 编码器后 Dual Picking 跌至 71.43%、Hand-over 跌至 11.43%；RGB+Depth 较纯 RGB 显著提升，而全 RGB-DF 综合最佳。

## 摘录 6：原文局限与工程边界（§5 Limitation, Appendix F.1）

- **计算延迟瓶颈：** 虽用单步特征提取 + 4 步 ODE，但三分支 DiT 前向仍耗时 990 ms（总周期 ~1.1 s，RTX 5090 FP8），~9 Hz 对更高频接触伺服或高速动态任务仍构成瓶颈。
- **视角与系统边界：** 当前主要针对第一视角（egocentric）单目 RGB-D 优化，多视角相机融合与多机器人协同的 4D 一致性仍是待解问题。
- **伪标注与编解码损耗：** Rynn4DDataset 1.0 依赖 DA3 与 DPFlow 伪标签，且光流采用色轮编码进 RGB MP4（存在压缩、量化与截断误差，Appendix F.1）。

## 对 wiki 的映射

- [`wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md`](../../wiki/entities/paper-rynnworld-4d-rgb-depth-flow.md) — 论文主实体页
- [World Action Models](../../wiki/concepts/world-action-models.md) — 4D 世界模型与策略接口对照
- [Generative World Models](../../wiki/methods/generative-world-models.md) — Wan2.2 扩散骨干与多模态生成路线
