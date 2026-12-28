# EgoTrack: Learning Humanoid Loco-Manipulation from Human Egocentric Demonstrations

> 来源归档（paper / arXiv 全文核对）

- **标题：** EgoTrack: Learning Humanoid Loco-Manipulation from Human Egocentric Demonstrations
- **类型：** paper
- **作者：** Bin Wang, Zenghao Tang, Pingrui Zhang, ZiRui Wang, Zhangrui Chen, Furui Xu, Liangjun Xing, Yufei Xue, Xinyi Chen, Kaixu Chen, Xiaoxu Xu, Jingbo Wang, Kailin Li, Weinan Zhang
- **arXiv：** [2612.25410](https://arxiv.org/abs/2612.25410)（v1，2026-12-15）
- **原文链接：** https://arxiv.org/html/2612.25410
- **代码仓库：** https://github.com/blinleaf/EgoTrack（截至 2026-12-28 仅含 README 与图片，标注 `Code coming soon`）
- **机构：** 浙江大学（ZJU）、上海人工智能实验室（Shanghai AI Lab）、上海交通大学（SJTU）、复旦大学（Fudan）、清华大学（Tsinghua）、中国科学技术大学（USTC）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 正文（第 1–5 节：Abstract、Introduction、Related Work、BFM 原生五点骨盆系增量动作空间、EgoTrack-Public 308K/1083h 公开视频管线、EgoTrack-Capture 仿真 ILC+视角重建管线、6B 双专家 WAM 与掩码重建损失、EgoInfra、G1 三主任务+搬箱评测、消融及 Limitations）并核查 GitHub README。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **BFM 原生动作空间**：以当前骨盆系下的 5 个关键点（pelvis、双掌、双踝）增量 $\Delta \mathbf{p}, \Delta \bm{\phi}$ 构成 30D（任务微调加双手夹爪共 32D），预测 40 步（50 Hz 下 0.8 s）交给冻结+门控适配器微调的 ScaleBFM 执行，省去部署期逆动力学模型。
2. **双管线数据**：① 预训练 `EgoTrack-Public`（308K 段、1,083 h，来自 EgoDex 与 Nymeria）保留原视角、抹人臂并按 SQP 重定向渲染 G1 臂（Dex3/Revo1）；② 微调 `EgoTrack-Capture`（3 任务共 274 段、2.0 h，上传 306 段导出率 89.5%，过 95 分位 5 cm 腕误差门控）在 MuJoCo 用部署 BFM 回放并做 3 轮 ILC 补偿，再按执行头部相机位姿重建视角（人机中位相机偏差 10.1–18.3 cm / 8.0°–18.6°）。
3. **6B 双专家 WAM**：Wan2.2-TI2V-5B 视频专家 + 1B 动作专家共享注意力，推理仅做 1 步视频去噪条件化动作；叠加像素掩码重建损失 $\mathcal{L}_{\mathrm{spatial}}$（$\lambda_{\mathrm{sp}}=0.1$）。
4. **真机结果**：Unitree G1 三项主任务（每项 12 次），仅 5 条遥操作均值进程成功 32.9%（总完成 3/36=8.3%），80 条遥操作 44.1%（7/36=19.4%），EgoTrack（5 条遥操作 + 274 段人类示范 + 预训练）达 **63.2%**（14/36=38.9%）；去公开预训练则跌至 46.7%（-16.5 pp）。另测双臂搬箱 12/15 vs 遥操作 0/15。

## 对 wiki 的映射

- [EgoTrack 论文实体页](../../wiki/entities/paper-egotrack.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
