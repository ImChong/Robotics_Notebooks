# PAVXploreRL: Physical-Action-Visual World Model Reinforcement Learning with Action Exploration

> 来源归档（paper / arXiv 全文核对）

- **标题：** PAVXploreRL: Physical-Action-Visual World Model Reinforcement Learning with Action Exploration
- **类型：** paper
- **作者：** Han Wang, Zijun Wang, Shuoshuo Xue, Rui Cao, Fengjiao Chen, Xiaodan Liang, Roy Ka-Wei Lee
- **arXiv：** [2607.16602](https://arxiv.org/abs/2607.16602)（v1 2026-07-18，本页核对 v3 2026-09-10）
- **原文链接：** https://arxiv.org/html/2607.16602
- **代码仓库：** https://github.com/Social-AI-Studio/PAVXploreRL（**已开源**，含可运行训练/推理/奖励系数搜索代码；仓内无 LICENSE 文件）
- **演示数据：** Hugging Face `Wehere/PAVXploreRL_Agibot_Subset`（按 README）
- **机构：** 新加坡科技设计大学（SUTD）、中山大学（SYSU）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v3 全文（第 1–5 节：Abstract、Introduction、Related Works、Wan2.2-TI2V-5B+Framepack 动作条件架构与 DiffusionNFT RL 管线、ID/OOD 统一 PAV 奖励与三类 OOD 动作扰动、两阶段 VJEPA-2 动作条件重训、Agibot/DROID 长时评测、消融、π₀/π₀.₅ 策略评测及结论局限），并核查 GitHub README 与 `scripts/train.sh`、`scripts/train_rl.sh`。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **PAV 统一奖励**：面向物理合理性（P）、动作遵循（A）、视觉保真（V），结合像素奖励（MSE/SSIM/LPIPS）、领域适配 VJEPA-2（原始帧 + GroundingDINO/SAM 分割出的本体帧，encoder 对 ID / predictor 对无 GT 视频的 OOD）及无参考视觉保真奖励（VF）。OOD 分支加入零动作静止预测惩罚（$\lambda_{\mathrm{static}}=0.8$）防止模型躺平静止。
2. **三类 OOD 动作扰动**：时间边界偏移 $\pm0.6$ s、幅值缩放 $\pm15\%$、累积高斯漂移（$\sigma=0.02$）；无需配对真值视频即可在 DiffusionNFT 框架下以 $\alpha_{\mathrm{OOD}}=0.1$ 做强化学习后训练（更新动作编码器与 LoRA）。
3. **主结果**：9.6 s 自回归长时评测，AgiBot 上 PSNR 20.52→21.20、SSIM 0.793→0.812、LPIPS 0.133→0.127、EPE 0.346→0.306、COS 0.203→0.231；DROID 上 PSNR 20.79→21.71、LPIPS 0.097→0.092、COS 0.168→0.197。作策略评测器时较 Ctrl-World 显著缓解成功率高估偏差。
4. **注意**：论文摘要与正文标题为 *Physical-Action-Visual World Model Reinforcement Learning with Action Exploration*；GitHub README 标题措辞略异（*World Model Reinforcement Learning for Physical-Action-Visual Targets with Out-of-Distribution Action Exploration*），仓库无 LICENSE。

## 对 wiki 的映射

- [PAVXploreRL 论文实体页](../../wiki/entities/paper-pavxplorerl.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
