# RynnWorld-Latent（arXiv:2610.36791）

> 来源归档（paper）

- **标题：** RynnWorld-Latent: A Cross-Embodiment World Model Conditioned on Universal Latent Actions
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.36791>
- **PDF：** <https://arxiv.org/pdf/2610.36791>
- **项目页：** <https://alibaba-damo-academy.github.io/RynnWorld-Latent.github.io>
- **代码：** <https://github.com/alibaba-damo-academy/RynnWorld-Latent>
- **入库日期：** 2026-10-28
- **提交日期：** 2026-10-27
- **通读：** 已完成
- **核对范围：** 已通读 `arXiv:2610.36791v1` HTML 全文（§1–§5 与 Appendix A–D），并查验官方仓库 `alibaba-damo-academy/RynnWorld-Latent @ f3ad876`（`scripts/train.py`、`scripts/inference/rollout.py`、`rynnworld_latent/action_conditioning.py`）与 HF `Alibaba-DAMO-Academy/RynnWorld-Latent`。
- **机构：** 香港中文大学（CUHK）、阿里巴巴达摩院（DAMO Academy）、湖畔实验室（Hupan Lab）
- **线索来源：** [人类视频怎样变成机器人能用的动作经验？](../blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)（具身智能小站，2026-10-28）
- **一句话说明：** 以冻结 RynnLAM 提取的 608 维连续潜在动作（`[512 运动 + 64 全局动作 + 32 相机]`）为跨本体统一条件接口，在无文本条件下训练跨人类/仿真/机器人的可控制世界模型，并经数字遥操作与首帧编辑数据合成反哺下游 VLA 策略。

## 开源状态

- **已开源（Apache-2.0，2026-12-11 复核）：** 仓库完整公开 World-Model SFT 训练（`scripts/train.py`）、目标本体后训练（`configs/posttrain/downstream.toml`）、推理（`scripts/inference/rollout.py`）、核心双塔+逐帧 FiLM/Gate 条件补丁（`rynnworld_latent/action_conditioning.py`）、bundled `rynnlam/` 推理/打标子包与 3 段示例数据；HF 公开主微调权重 `Alibaba-DAMO-Academy/RynnWorld-Latent`。
- **未公开/门控边界：** 上游底座 NVIDIA `Cosmos3-Edge`（3.37B）与 `Wan2.2_VAE` 需向 NVIDIA 申请 HF 门控权限下载；`rynnlam/` 仅含推理与密集打标，不含 RynnLAM 训练代码；真机 Marvin-WUJI / Astribot-S1 遥操作硬件驱动与完整 84.8M 帧 `RynnWorld-Latent-80M` 合成语料未随代码仓发布。

## 全文核心摘录与口径核对

- **双通路无文本注入：** 608 维潜在动作经分流双塔线性映射 + 残差 MLP 注入联合自注意力（`5×` 学习率），同时零初始化门控加法 + 每帧 FiLM（`q <- (q * (1 + gamma_j) + beta_j) + g * tau_j`）对齐未来潜帧 `1..20`。
- **预训练规模口径差异（已核实）：** 论文 `arXiv:2610.36791v1` Table 1 明确统计预训练为 **23 个数据集、6,189.99 小时、256.7 万回合、5.535 亿帧（553.50M）**（其中真机 319.16M + 仿真 104.35M + 人类 129.99M）；官方仓库 README 则记录发布权重的混合配方为 **32 个数据集、>2.65 亿帧**——对应论文手稿口径与公开模型混合批次的统计差异。
- **下游验证：** 合成语料 `RynnWorld-Latent-80M`（约 84.8M 帧 / 800h）用于中训提升 LIBERO（`π₀` 94.4%→96.1%，LIBERO-Plus 53.6%→79.4%；`π₀.₅` 96.9%→97.8%，LIBERO-Plus 84.4%→84.8%）及 4 项真机任务（Marvin-WUJI `π₀.₅` 达 94.29% / 97.14%，Astribot-S1 达 60.00% / 68.57%）。

## 对 wiki 的映射

- [paper-rynnworld-latent](../../wiki/entities/paper-rynnworld-latent.md)
- [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md)
