# DartControl: A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control（arXiv:2410.05260）

> 来源归档（ingest）

- **标题：** DartControl: A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control（简称 **DART**）
- **类型：** paper / text-to-motion / diffusion / autoregressive / spatial-control / human-motion
- **arXiv abs：** <https://arxiv.org/abs/2410.05260>
- **PDF：** <https://arxiv.org/pdf/2410.05260>
- **版本：** arXiv:2410.05260v3（2025-04-14，ICLR 2025 录用版，共 24 页）
- **项目页：** <https://zkf1997.github.io/DART/> — 归档见 [`sources/sites/dart-control-project.md`](../sites/dart-control-project.md)
- **代码：** <https://github.com/zkf1997/DART> — 归档见 [`sources/repos/zkf1997_dart.md`](../repos/zkf1997_dart.md)
- **作者：** Kaifeng Zhao, Gen Li, Siyu Tang（ETH Zürich）
- **会议：** ICLR 2025
- **入库日期：** 2026-06-09
- **核对范围：** 通读 arXiv:2410.05260v3 全文（第 1–24 页：Abstract、Sec. 1–5、Alg. 1–5、Tab. 1–5 及 Appendix A–K）
- **通读：** 已完成
- **一句话说明：** **自回归运动原语 + 潜扩散**：在 **在线文本流** 与 **运动历史** 条件下实时合成任意长人体运动，并在同一潜空间用 **噪声优化** 或 **RL 策略** 实现 **空间目标/场景几何** 约束控制。

## 相关资料（策展）

| 类型 | 链接 | 说明 |
|------|------|------|
| 训练数据 | [AMASS](https://amass.is.tue.mpg.de/) | 大规模 SMPL 人体动捕；VAE 压缩可缓解原始数据抖动/毛刺 |
| 离线长序列组合 | FlowMDM [Barquero et al., 2024] | 需预知全时间线、离线慢速；DART 宣称 **~10×** 生成速度且在线 |
| 潜空间编辑 | DNO [Karunratanakul et al., 2024b] | 全序列显式表示上的扩散噪声控制；DART 原语空间在 **语义对齐** 上更优 |
| 并发自回归扩散 | CloSD [Tevet et al., 2025] | 目标关节位置条件 + 配对控制数据；DART 仅用 **motion-only** 数据学潜空间再后验控制 |
| 物理后处理 | PHC（Perpetual Humanoid Control） | 项目页演示：DART 运动学输出 + PHC 物理跟踪可减轻穿模/滑步 |

## 摘要级要点

- **问题：** 主流 text-to-motion 生成 **短、孤立** 片段；**长时连续**、**在线文本流**、**空间约束**（关键点/路点/场景 SDF）三者同时满足仍难。
- **表示：** 重叠 **运动原语** $\mathbf{P}^i=[\mathbf{H}^i,\mathbf{X}^i]$：历史 $H{=}2$ 帧 + 未来 $F{=}8$ 帧；SMPL-X 过参数化 **276 维/帧**（根位姿、局部旋转、关节位置、一阶差分）；原语在骨盆局部坐标系 canonicalize。
- **生成骨干：** **运动原语 VAE**（Transformer，借鉴 MLD）压缩未来帧 → **潜扩散去噪器**（CLIP 文本 + 历史条件，**10 步** DDPM/DDIM + classifier-free guidance）；**scheduled training** 渐进引入测试时历史分布以稳定长 rollout。
- **效率：** 单卡 RTX 4090 **>300 FPS** 自回归生成；RL 路点控制 **~240 FPS**。
- **空间控制：** 将 DDIM 采样视为 $\mathbf{Z}_T \mapsto$ 运动 的确定性映射，在潜噪声上最小化目标距离 + 场景/物理正则：
  - **梯度优化**（Alg. 2）：in-between、人体–场景交互（SDF 足地接触/碰撞）
  - **RL 策略**：潜噪声为动作空间，文本条件路点到达
- **语义注意：** 粗粒度 **整句多动作** 标签会导致原语级 **随机跳转**；需拆成 **逐动作短 prompt** 序列。

## 全文核对摘录（面向 wiki 编译）

### 1) 原语表示与规范化（Sec. 3.1, Appendix A & B）

- **276 维特征构成：** $(t, R, \theta, J, dt, dR, dJ)$，分别为根平移 $t \in \mathbb{R}^3$、6D 根朝向 $R \in \mathbb{R}^6$、21 个局部关节 6D 旋转 $\theta \in \mathbb{R}^{21 \times 6}$、22 个关节位置 $J \in \mathbb{R}^{22 \times 3}$ 及平移/朝向/关节位置的一阶时间差分（$dt \in \mathbb{R}^3, dR \in \mathbb{R}^6, dJ \in \mathbb{R}^{22 \times 3}$）。直接保留关节旋转 $\theta$ 避免 HML3D 逆运动学重构耗时，保留关节位置 $J$ 方便足地防滑步与空间约束优化。
- **局部坐标系规范化（Alg. 3）：** 原点置于首帧骨盆（pelvis），$X$ 轴取左髋指向右髋向量的水平投影，$Z$ 轴竖直向上（逆重力方向），$Y = Z \times X$；生成后逆变换回世界坐标。
- **数据集配置：** BABEL（30 fps，基于类别频率重要性采样，固定男性/零体型 $\beta=0$）；HML3D（20 fps，仅取带 SMPL 真值的子集，剔除缺关节旋转的 HumanAct12 与镜像序列）。

### 2) 原语 VAE 与潜扩散去噪器（Sec. 3.2, Alg. 1, Appendix C & D）

- **Motion Primitive VAE：** 编码器与解码器均为 7 层带跳跃连接的 Transformer Encoder（`hidden_dim=256`, `ff_size=1024`, `4 heads`, `dropout=0.1`, `gelu`，潜变量维度 `256`）。损失 $L_{VAE} = L_{rec} + w_{KL} L_{KL} + w_{aux} L_{aux} + w_{SMPL} L_{SMPL}$，$w_{KL}=10^{-6}$（消融表明若设 $w_{KL}=1$ 重建误差从 `0.08` 升至 `0.44`，翻筋斗等复杂动作失真）、$w_{aux}=100$（平滑一阶差分，可将重建 jerk 从 `3.67` 降至 `2.45`）、$w_{SMPL}=100$。解码器仅输入零 token + 潜变量 $z$ + 历史 $H$。训练后按 batch 统计潜变量方差并缩放至单位标准差。
- **潜扩散去噪器与 Scheduled Training（Alg. 4–5）：** 预测干净潜变量 $\hat{\mathbf{z}}_0 = G(\mathbf{z}_t, t, \mathbf{H}, c)$，使用 **10 步 DDPM + cosine noise schedule**，文本以 `0.1` 概率随机 mask（推理 CFG 权重 $w=5$）。损失 $L_{denoiser} = L_{simple} + w_{rec} L_{rec} + w_{aux} L_{aux}$（$w_{rec}=1, w_{aux}=10^4$，省略 SMPL 前向以加速训练）。Scheduled training 分三阶段（各 `100K` iters，AdamW `lr=1e-4` 线性退火，单序列最多 `4` 次 rollout）：全真值历史 → 线性概率替换为 rollout 历史 → 全 rollout 历史（使用止梯度的完整 DDPM 采样结果更新历史）。

### 3) 潜空间空间控制（Sec. 3.3, Alg. 2, Eq. 2–3, Appendix F & G）

- **潜噪声空间确定性映射：** 固定 DDIM 采样步（**不跳步**，文中指出 DDIM 跳步会导致运动伪影），将 $\text{ROLLOUT}(\mathbf{Z}_T, \mathbf{H}_{seed}, C)$ 视为从初始潜噪声列表到运动序列的确定性可微映射。
- **梯度噪声优化（Alg. 2 & Appendix F）：** Adam（`lr=0.05` 线性退火至 0，100–300 步，单位梯度归一化）；60 帧 100 步耗时约 `74 s`。场景交互把 3D 场景转为 SDF $\Psi(\cdot)$，加入穿模惩罚 $cons_{coll}(J) = -\sum_{k=1}^{22}(\Psi(J_k) - \tau_k)_-$ 与足地接触正则 $cons_{cont}(J) = (\min_{k \in Foot}\Psi(J_k) - \tau)_+$。
- **RL 路点到达（Appendix G）：** 4 层残差 MLP Actor/Critic（`hidden=512`），输出经 $4\tanh(x)$ 裁剪至 $[-4, 4]$；观测含 512D CLIP 文本、552D 历史运动、相对地板高度 1D、目标距离（截断 5 m）及局部方向（120° FOV）。PPO 奖励包含距离进展 $r_{dist}$、0.3 m 到达奖励 $r_{succ}$、朝向对齐 $r_{ori}$ 与防滑步/防穿地惩罚（$w_{dist}=1, w_{succ}=1, w_{ori}=0.1, w_{skate}=100$，步行 $w_{floor}=100$，跑/单脚跳 $w_{floor}=10$）。

### 4) 实验、消融与局限（Sec. 4–5, Tab. 1–5, Appendix E, H–K）

- **BABEL 时序文本组合（Tab. 1–2，单卡 RTX 4090 / i7-13700K / 64 GiB / Ubuntu 22.04.4）：** 片段 FID `3.79`（FlowMDM `5.81`）、过渡 FID `1.86`（FlowMDM `2.39`）、R-prec `0.62`（FlowMDM `0.67`，因在线收到新提示后需自然过渡时间而略低）；生成速度 `334 FPS` vs FlowMDM `31 FPS`、首帧延迟 `0.02 s` vs `161.29 s`、显存 `2394 MiB` vs `11892 MiB`。256 组 AMT 盲测人类偏好胜率：真实感 `53.3% vs 46.7%`，语义 `51.3% vs 48.7%`。
- **消融实验（Tab. 5）：** 去 VAE（`DART-VAE`）使过渡峰值 Jerk 从 `0.06` 飙升至 `0.20`、AUJ 从 `0.21` 升至 `0.96`；去 scheduled training（`DART-schedule`）使 R-prec 从 `0.62` 跌至 `0.39`；单帧自回归（$H=1, F=1$）R-prec 仅 `0.29`、FID 恶化至 `10.31`；扩散步数降至 5–10 步保持质量，降至 2 步则 FID 恶化至 `4.44`。
- **HML3D In-betweening（Tab. 3）：** 目标关键帧误差 `0.59 cm`（DNO `4.24 cm`、OmniControl `7.79 cm`），足滑步 `2.98 cm/s`（DNO `5.38 cm/s`），Jerk `0.61`。
- **RL 路点控制（Tab. 4）：** `walk` / `run` / `hop on left leg` 均达到 `1.0` 成功率（GAMMA `0.95`），耗时 `17.08 / 10.55 / 20.50 s`（GAMMA `31.44 s`），速率 `240 FPS`。
- **局限与物理后处理（Sec. 5 & Appendix H–J）：** (1) 依赖 BABEL 帧级细粒度标注；在 HML3D 粗句级多动作标注上会产生动作随机跳转；(2) 单文本超长 rollout 对周期性动作（jog/cartwheel/dance）稳定，但对有终止边界态的动作（如 `kneel down`）会在边界态附近波动；(3) 开放词汇泛化受限于动捕数据规模；(4) 纯运动学输出在爬行等动作会有手/足穿模，Appendix H 演示可与物理跟踪器 PHC 实时串联消除穿模。

## 对 wiki 的映射

- 沉淀方法页：[dart-control](../../wiki/methods/dart-control.md)
- 交叉（见方法页「关联页面」）：`wiki/methods/diffusion-motion-generation.md`、`wiki/methods/hy-motion-1.md`、`wiki/methods/genmo.md`、`wiki/entities/awesome-text-to-motion-zilize.md`、`wiki/entities/phc.md`、`wiki/entities/amass.md`
