---
type: entity
project_id: pavxplorerl
arxiv: "2607.16602"
code: https://github.com/Social-AI-Studio/PAVXploreRL
tags: [paper, world-model, reinforcement-learning, video-generation, policy-evaluation, sutd, sysu]
status: complete
updated: 2026-12-28
summary: "结合 DiffusionNFT 与定制动作条件 VJEPA-2（原始+本体分割帧），在无真值视频的 OOD 扰动动作上联合优化物理合理性、动作遵循与视觉保真（PAV），缓解策略评测高估。"
original: ../../sources/papers/pavxplorerl-arxiv-2607-16602.md
sources:
  - ../../sources/papers/pavxplorerl-arxiv-2607-16602.md
  - ../../sources/repos/pavxplorerl.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/generative-world-models.md
  - ../methods/reinforcement-learning.md
  - ../methods/embodied-agent-benchmarking.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# PAVXploreRL：面向 PAV 目标的动作探索世界模型强化学习

[arXiv:2607.16602v3](https://arxiv.org/abs/2607.16602) · [GitHub（已开源，无 LICENSE）](https://github.com/Social-AI-Studio/PAVXploreRL)

## 一句话定义

在 SFT 动作条件视频世界模型（Wan2.2-TI2V-5B + Framepack）之上，用 `DiffusionNFT` 与领域适配的双流 `VJEPA-2` 奖励模型同时在有真值 ID 轨迹与无视频 OOD 扰动动作上联合优化物理合理性、动作遵循与视觉保真的 RL 后训练框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAV | Physical Plausibility, Action Adherence, Visual Fidelity | 动作条件世界模型的三大优化目标 |
| OOD | Out-of-Distribution | 经扰动构造、无配对实拍视频的分布外动作 |
| DiffusionNFT | Diffusion Negative-aware Fine-Tuning | 无需 log-likelihood 存储轨迹的扩散强化学习方法 |
| EPE / COS | End-Point Error / Cosine Similarity | 衡量光流运动幅度与方向一致性的动作遵循指标 |
| VJEPA-2 | Video Joint-Embedding Predictive Architecture 2 | 经机器人数据多步自回归重训的潜空间奖励模型 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | PAVXploreRL: Physical-Action-Visual World Model Reinforcement Learning with Action Exploration |
| 机构 | 新加坡科技设计大学（SUTD）、中山大学（SYSU） |
| 版本 | arXiv:2607.16602v1（2026-07-18）/ v3（2026-09-10） |
| 数据集 / 底座 | AgiBot Alpha（92K / 590h）、DROID（76K / 350h）；Wan2.2-TI2V-5B + Framepack |
| 开源状态 | **已开源（可运行）**；注意仓库内未见 `LICENSE` 文件 |

## 为什么重要

现有动作条件视频世界模型大多只用「成功专家轨迹 + 像素重建损失」训练，遇到次优策略发出的分布外（OOD）动作时容易出现「把失败画成成功」的高估偏差；而 OOD 动作又没有对应实拍视频，难以进入监督训练。

## 核心原理

1. **三类 OOD 动作探索扰动**（对非静态片段按手与位置/旋转/夹爪独立施加）：时间边界偏移 $\pm0.6\text{ s}$；幅值缩放 $\pm15\%$；累积高斯漂移（$\sigma=0.02$）。以概率 $\alpha_{\mathrm{OOD}}=0.1$ 采入 RL 训练。
2. **双流定制 VJEPA-2 奖励**：冻结编码器，两阶段重训动作条件预测器（Stage 1 单步，Stage 2 混合原始帧与 GroundingDINO+SAM 分割出的本体帧做多步自回归累计损失）：
   - **ID 分支（有 GT 视频）**：$r_{\mathrm{ID}} = \lambda_{\mathrm{pixel}} r_{\mathrm{pixel}} + \lambda_{\mathrm{VJEPA}} r_{\mathrm{VJEPA-E}} + \lambda_{\mathrm{VF}} r_{\mathrm{VF}}$（$\lambda_{\mathrm{VJEPA}}=0.2, \lambda_{\mathrm{VF}}=0.1$）。
   - **OOD 分支（无 GT 视频）**：用预测器对比生成帧特征 $r_{\mathrm{VJEPA-P}}(A)$ 并减去零动作静止预测惩罚 $\lambda_{\mathrm{static}} r_{\mathrm{VJEPA-P}}(A_0)$（$\lambda_{\mathrm{static}}=0.8$），防止模型以「画面不动」刷高潜特征相似度，再叠加本体流（$\lambda_{\mathrm{emb}}=0.5$）与无参考 VF 奖励。
3. **DiffusionNFT 后训练**：仅更新动作编码器与 LoRA 模块，构造正/负隐式去噪目标 $\hat{\mathbf{x}}_0^\pm$，用组归一化标量奖励 $r\in[0,1]$ 加权去噪损失。

## 流程总览

```mermaid
flowchart TD
  DATA["AgiBot / DROID 历史帧 + 动作"] --> MODE{"Bernoulli (α_OOD=0.1)"}
  MODE -->|ID| WM["Wan2.2-TI2V-5B + Framepack 采样 G 组视频"]
  MODE -->|OOD 扰动| WM
  WM -->|ID| RID["像素 + VJEPA-E (raw+emb) + VF 奖励"]
  WM -->|OOD| ROOD["VJEPA-P (raw+emb) - 静止惩罚 + VF 奖励"]
  RID --> NFT["DiffusionNFT 更新动作编码器与 LoRA"]
  ROOD --> NFT
```

## 源码运行时序图

对齐开源仓 `Social-AI-Studio/PAVXploreRL` 的 `scripts/train.sh`、`scripts/train_rl.sh` 与 `inference/inference_videos.py`。

```mermaid
sequenceDiagram
    autonumber
    participant SH as scripts/train.sh · train_rl.sh
    participant TR as train/training.py (torchrun)
    participant VJ as vjepa2/ (奖励模型)
    participant CS as inference/coefficient_selection_step1/2.py
    participant INF as inference/inference_videos.py
    participant EV as inference/evaluate_inference_videos.py
    SH->>TR: SFT 预训练 (--deepspeed configs/zero1.json --config configs/agibot.yaml)
    TR-->>SH: agibot_pretrain checkpoint (80K 步)
    SH->>VJ: 两阶段重训动作条件 VJEPA-2
    CS->>CS: 12 类失真视频自动筛选奖励权重
    SH->>TR: RL 后训练 (--config configs/agibot_rl.yaml --reward_config vjepa2/...)
    TR-->>INF: agibot_rl model.safetensors
    INF->>EV: 9.6s 自回归生成 (--noisy_action True/False) 并计算指标
```

复现路径：`conda env create -f env.yml` → `pretrained_models/baseline_download.py` 与 SAM 权重 → 先跑 `bash ./scripts/train.sh` 完成 SFT（~80K 步）→ 再跑 `bash ./scripts/train_rl.sh` 进行 RL 后训练；推理测试直接调用 `python ./inference/inference_videos.py --chunk_size 9.6`。

## 实验与评测

- **9.6 s 自回归长时评测**：
  - **AgiBot**：SFT（PT）→ RL 后，PSNR 20.52 → **21.20**、SSIM 0.793 → **0.812**、LPIPS 0.133 → **0.127**、EPE 0.346 → **0.306**、COS 0.203 → **0.231**、VJEPA Enc 0.524 → **0.521**。
  - **DROID**：PSNR 20.79 → **21.71**、SSIM 0.814 → **0.828**、LPIPS 0.097 → **0.092**、COS 0.168 → **0.197**（显著优于复现 Ctrl-World）。
- **奖励消融（AgiBot 1K RL 步）**：去掉静止惩罚令 VJEPA Pred 误差从 0.373 恶化到 **0.409**；去掉本体流、VF 或 OOD 分支均一致退化。
- **VLA 策略评测器（DROID 5 任务，π₀ / π₀.₅，各 10 回合）**：相比 Ctrl-World 显著缓解成功率高估，能更真实渲染抓取滑脱与碰撞失败。

## 与其他工作对比

- 相比 **Ctrl-World / DreamDojo**：不仅靠专家 SFT，而是显式在 OOD 动作上引入免 GT 视频的潜空间 RL 奖励。
- 相比 [Post-training World Models for Control](paper-post-training-world-models-control.md)：后者用零阶 ES 直接优化规划终端距离，本工作用 DiffusionNFT 优化像素级世界模型的 PAV 综合质量与评测保真度。

## 工程实践

- 训练成本较高：8×H200 上 SFT 80K 步约 3 天，RL 5K 步约 5 天，VJEPA-2 两阶段共约 8 天；适合作为后训练阶段。
- 仓库 `coefficient_selection_step1/2.py` 提供了 12 类合成失真自动选权脚本，避免盲调多目标奖励系数。
- `scripts/train.sh` 依赖集群变量 `AFO_ENV_CLUSTER_SPEC`，单机运行需传 `--test` 并检查 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8`（脚本写死 9 项，按实机卡数修改）。

## 局限与风险

- 仅单视角（未显式建模多视角一致性）；长 rollout 加奖励计算导致 RL 耗时高。
- 论文首版提交于 2026-07-18（v3 2026-09-10），并非年末首发工作；仓库内未提供 `LICENSE` 文件，使用前需确认授权。

## 结论

**一句话总判：让视频世界模型当好「策略考官」，光刷专家视频不够，必须在没有实拍答案的扰动动作上做防静止作弊的潜空间 RL。**

1. **零动作静止惩罚是 OOD 潜奖励的生命线**：去掉后预测误差立即由 0.373 暴涨到 0.409。
2. **本体分割流直击动作遵循**：GroundingDINO+SAM 扣出机械臂后，避免背景运动淹没抓手误差。
3. **注意工程复用边界**：仓库无 LICENSE，单机启动前须核对 `train.sh` / `train_rl.sh` 的设备与集群环境变量。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [强化学习](../methods/reinforcement-learning.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [PAVXploreRL 论文全文归档（arXiv:2607.16602）](../../sources/papers/pavxplorerl-arxiv-2607-16602.md)
- [官方仓库归档](../../sources/repos/pavxplorerl.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [arXiv 原文 v3](https://arxiv.org/abs/2607.16602)
- [GitHub 官方仓库](https://github.com/Social-AI-Studio/PAVXploreRL)
