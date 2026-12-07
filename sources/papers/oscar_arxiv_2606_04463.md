# OSCAR: Omni-Embodiment Action-Conditioned World Model for Robotics（arXiv:2606.04463）

> 来源归档（ingest）

- **标题：** OSCAR: Omni-Embodiment Action-Conditioned World Model for Robotics
- **类型：** paper / action-conditioned video world model / cross-embodiment / policy evaluation
- **arXiv：** <https://arxiv.org/abs/2606.04463>（PDF：<https://arxiv.org/pdf/2606.04463.pdf>）
- **项目页：** <https://wuzy2115.github.io/oscar-project-page/>
- **代码：** <https://github.com/wuzy2115/oscar-public>
- **作者：** Zhuoyuan Wu（Peking University）、Jun Gao（University of Michigan, NVIDIA）
- **版本：** arXiv:2606.04463v2（2026-06-04，共 26 页）
- **入库日期：** 2026-06-20
- **核对范围：** 通读 arXiv:2606.04463v2 全文正文 §1–§6 及技术附录 A.1–A.11（含 Table 1–12、Fig. 1–13），并核对官方项目页与 `wuzy2115/oscar-public` 推理源码
- **通读：** 已完成
- **一句话说明：** 以 **2D 运动学骨架渲染** 作跨具身统一动作条件、经 **四阶段数据管线** 从 216 万源视频筛得 18 万高质量片段，在 **单张 GH200** 上微调 **Cosmos-Predict2.5-2B**；开环视频质量超越 14B Kinema4D 等基线，且在 **RoboArena** 七策略虚拟评测上与真机排名 **强相关**（MMRV **0.571**、Spearman **ρ +0.750**、Pearson **r +0.852**）。

## 摘要级要点

- **问题：** 动作条件视频世界模型用于真机策略评估时面临三难——训练数据场景窄、动作跟随不精确、跨具身泛化差。
- **数据管线（四阶段）：** ① 策展（5 机器人集 + 2 人类 egocentric 集，公开约 216 万集）→ ② 质量过滤（长度 ≥70 帧、静态相机、有效动作、骨架可见）→ ③ 语义去重（SigLIP 视觉聚类 + 轨迹 RMS 验证）→ ④ Qwen3-VL-30B-A3B-Instruct 字幕；最终 **180,657** 集（机器人 94,830 + 人类 85,827）。
- **动作条件：** 将 URDF/MANO 前向运动学投影为 **2D 骨架线框**（无纹理），经 WAN 2.1 VAE 编码后与目标视频 latent 分别经 patch embedder 映射再 **逐 token 相加** 注入 DiT；首帧 RGB 锚定外观与场景。
- **训练：** 基于 **Cosmos-Predict2.5-2B**（rectified-flow DiT）；Stage 1 **15k iter** 四具身机器人；Stage 2 机器人+人类混合 **warm-start**；**单 GH200** 完成微调。
- **开环生成（Table 2，四具身均值）：** PSNR **24.24**、SSIM **0.846**、LPIPS **0.094**、FVD **7.08**、FID **15.07**、FPS **2.214**——优于 14B Kinema4D、Genie Envisioner、EnerVerse-AC 等。
- **策略评估（RoboArena，65 session × 7 DROID 通用策略）：** 骨架条件 MMRV **0.571**、Spearman **ρ +0.750**、Pearson **r +0.852**、$\text{SISR}_\Delta$ **1.73 pp**；优于 latent-action 与 mesh 条件消融。
- **开源：** 推理代码与 `oscar_diffusers`/`oscar_diffsynth` 封装（Apache-2.0）、`OSCAR-2B` 模型权重及处理后数据集/策略 rollout 视频已发布（公开仓不含训练入口；部分上游数据集与 MANO/HaMeR 为非商用许可）。

## 核心论文摘录（MVP）

### 1) 骨架渲染作跨具身统一条件

- **链接：** §3.2；Fig. 2–3
- **摘录要点：** 对机器人 URDF 与人类 MANO 手，用 FK + 相机投影栅格化运动学树为黑底线框；与 mesh/pointmap 相比 **不绑定外观纹理**，与 latent-action 相比 **像素级对齐、动作跟随更准**；骨架 latent 与视频 latent 经独立 patch embedder 后 **相加** 送入 DiT。
- **对 wiki 的映射：**
  - [OSCAR](../../wiki/entities/paper-oscar.md) — 条件注入与跨具身动机。
  - [Generative World Models](../../wiki/methods/generative-world-models.md) — 显式几何条件支路。

### 2) 四阶段数据管线与去重

- **链接：** §4；Tab. 1
- **摘录要点：** 来源含 DROID、RH20T、InternData-A1、AgiBot-Beta、AIROA-MoMa、EgoDex、EPIC-Kitchens；过滤后机器人子集 **94,830**、人类 **85,827**；去重用 SigLIP 余弦 **>0.95** 候选对 + 64 步轨迹 RMS 自适应阈值，避免「同景不同动作」误删。
- **对 wiki 的映射：**
  - [OSCAR](../../wiki/entities/paper-oscar.md) — 数据金字塔与 Mermaid 管线图。
  - [robot-world-models-training-loop-taxonomy](../../wiki/overview/robot-world-models-training-loop-taxonomy.md) — 异构数据混合坐标。

### 3) 开环视频质量与条件/数据消融

- **链接：** §5.2–5.3；Tab. 2–3
- **摘录要点：** 2B OSCAR 在多数指标上优于或接近最优，且快于 14B Kinema4D；消融：mesh 与 skeleton 生成指标接近，但 mesh 依赖具身 URDF、难混入人类数据；**+Human warm-start** 优于 robot-only 与从头混合（PSNR **24.24** vs **23.48**）。
- **对 wiki 的映射：**
  - [OSCAR](../../wiki/entities/paper-oscar.md) — 基准对比表与消融节。

### 4) RoboArena 虚拟策略评估闭环

- **链接：** §5.4；Fig. 1, Fig. 11–13；Tab. 4；Appendix A.10
- **摘录要点：** 对 7 个开源 DROID 通用策略（π₀-flow、π₀-FAST、PG 系列等）在 65 session 上自回归 rollout（共 455 个 `(session, policy)` 单元、1,365 对配对比较）；MoGe-v2 估内参、CtRNet-X 回归关键点并求解 BPnP 估相机-基座外参；对每个 rollout 均匀采样 32 帧（`512×288`）交 **GPT-5**（`gpt-5-2025-08-07`，high reasoning effort）判二值成功/部分进度与配对偏好；在 100 条真实夹（50 成功/50 失败）校准上 GPT-5 与人类标签一致率 78/100（specificity **0.90**、recall **0.66**、Pearson $r=0.58$，$p<10^{-7}$），偏保守而不虚高；骨架条件 MMRV **0.571**、Spearman **ρ +0.750**、Pearson **r +0.852**、$\text{SISR}_\Delta$ **1.73 pp**。
- **对 wiki 的映射：**
  - [OSCAR](../../wiki/entities/paper-oscar.md) — 策略评估协议与 VLM 裁判校准。
  - [RoboArena](../../wiki/methods/roboarena.md) — 分布式真机评测与 WM 代理评估衔接。
  - [world-models-route-03-virtual-sandbox](../../wiki/overview/world-models-route-03-virtual-sandbox.md) — 虚拟沙盒路线补例。

### 5) 训练细节、基线对照与局限（正文 §6 与附录 A.1–A.4, A.6–A.11）

- **链接：** §6；Appendix A.1–A.4, A.6–A.11；Tab. 5–12；Fig. 5–10
- **摘录要点：**
  - **训练实现（A.3）：** AdamW（lr `3e-5`，batch size `16`），logit-normal 时间步采样与重加权，`shift=5`；频率回火采样权重 $w_i \propto n_{\text{frames},i}^{1/3}$（$T=3$）；81 帧窗口起始帧以开合信号（夹爪开度/人手归一化指尖弯曲）中点穿越的梯形先验偏向抓取/释放时刻；训练期 0.2 概率丢弃骨架条件做 CFG，推理 guidance scale `w=6`。
  - **数据筛选细节（A.1.1）：** RH20T 仅用 `cfg5`（Franka）与 `cfg7`（KUKA），排除 `cfg1`（缺本体状态）与 `cfg3`（相机外参标定偏差大导致骨架错位）；caption 使用 `Qwen3-VL-30B-A3B-Instruct`（vLLM）生成 80–100 词英文描述。
  - **Latent-action 消融管线（A.4）：** 每臂 7-D 增量（3 局部平移+3 欧拉旋转放大 20×+1 夹爪）拼成 14-D（单臂后 7 维补零），80 步展平为 1120-D，经两层 MLP 映射为 `D=2048` 时间步 token 与 `3D` adaLN 调制信号。
  - **分具身结果（A.6 Tab. 6–11）与人类 OOD 探测（A.9 Fig. 9–10）：** 200 条评测集按 $\sqrt{N}$ 配额抽自 6 个子集（AgiBot G1 `75`、AIROA-MoMa `23`、DROID `29`、InternData `30`、RH20T-cfg5 `23`、RH20T-cfg7 `21`）；在未参与训练的 Ego4D 上受限于未见场景纹理，像素保真度下降但 MANO 骨架仍可约束手部粗略运动。
  - **原文局限与许可（§6, A.11 Tab. 12）：** (1) 可用数据规模受限于各数据集相机内外参标定与运动学标注质量，标定误差直接导致骨架–RGB 错位；(2) 仅处理静态相机片段，相机运动留待后续工作；(3) 2B 骨干限制了更高保真度与跨场景泛化，扩至更大骨干需更多算力；(4) InternData-A1、AgiBot、AIROA-MoMa、EgoDex、EPIC-Kitchens 及 MANO/HaMeR 均含非商用许可约束。
- **对 wiki 的映射：**
  - [OSCAR](../../wiki/entities/paper-oscar.md) — 工程实践、局限与风险及分具身实验细节。

## BibTeX（arXiv）

```bibtex
@misc{oscar2026,
  title         = {OSCAR: Omni-Embodiment Action-Conditioned World Model for Robotics},
  author        = {Wu, Zhuoyuan and Gao, Jun},
  year          = {2026},
  eprint        = {2606.04463},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2606.04463}
}
```

## 对 wiki 的映射

- 主实体页：[`wiki/entities/paper-oscar.md`](../../wiki/entities/paper-oscar.md)
- 代码归档：[`sources/repos/oscar_public.md`](../repos/oscar_public.md)
- 项目页：[`sources/sites/oscar-project-page.md`](../sites/oscar-project-page.md)
- 互链：[Generative World Models](../../wiki/methods/generative-world-models.md)、[RoboArena](../../wiki/methods/roboarena.md)、[Cosmos 3](../../wiki/entities/cosmos-3.md)、[Video-as-Simulation](../../wiki/concepts/video-as-simulation.md)、[robot-world-models-training-loop-taxonomy](../../wiki/overview/robot-world-models-training-loop-taxonomy.md)
