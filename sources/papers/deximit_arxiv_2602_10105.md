# DexImit: Learning Bimanual Dexterous Manipulation from Monocular Human Videos（arXiv:2602.10105）

- **标题：** DexImit: Learning Bimanual Dexterous Manipulation from Monocular Human Videos
- **作者：** Juncheng Mu\*, Sizhe Yang\*, Yiming Bao, Hojin Bae, Tianming Wei, Linning Xu, Boyi Li†, Huazhe Xu†, Jiangmiao Pang†
- **机构：** 上海人工智能实验室（Shanghai AI Laboratory）、清华大学（Tsinghua University）、香港中文大学（CUHK）、英伟达（NVIDIA）
- **发表：** RSS 2026（项目页与官方仓库均标注 `[RSS 2026]`；arXiv:2602.10105v1，2026-02-10）
- **原始链接：**
  - arXiv 摘要：<https://arxiv.org/abs/2602.10105>
  - HTML 全文：<https://arxiv.org/html/2602.10105>
  - 项目页：<https://mujc2021.github.io/deximit/>
  - 官方仓库：<https://github.com/mujc2021/DexImit-Open>
- **入库日期：** 2026-12-30
- **通读：** 已完成
- **核对范围：** 通读 `https://arxiv.org/html/2602.10105` 全文（Abstract、§I–§VI、Appendix A.2–C 含 Table I–III 运行时间与局限）、项目页 `https://mujc2021.github.io/deximit/` 及官方仓库 `mujc2021/DexImit-Open` 根目录、`README.md` 与 `pipeline.sh`；未在本地 GPU 运行管道或真机验证。

## 论文核心要点（v1 原文核对）

1. **四阶段管道（§III）：**
   - **4D 重建（§III-A）：** Qwen3-VL 识别操作物体 → Grounded-SAM-2 分割物体/左右手/桌面掩码 → SpatialTracker v2 估无尺度深度 → 用人手尺寸先验做 `align-render-align` 求 PCA 全局尺度因子 `s` 得近度量深度 `D̂` → SAM3D 生成物体网格并再次 `align-render-align` → FoundationPose++ 追物体 6D 位姿 + WiLoR 与深度对齐追手 → 由桌面法向 (`z_w`) 与首帧双手垂直平分线投影 (`x_w`) 建立世界系 `T_{c→w}`（默认 `x=0.6`）。
   - **子任务分解与双手调度（§III-B，Algorithm 1）：** 定义 Task `τ=(E_τ, o_τ, S_τ, k_τ)` 与子动作 `a_s ∈ {pregrasp, grasp, motion, release}`，用 Action-Centric Scheduling 算法支持单手、双手协作与双手异步并发任务。
   - **源动作生成（§III-C）：** 凸包对跖点初始化 + BODex 式力闭合优化（平衡力旋量残差、接触距离、手物与手手穿透），按与参考人手姿态距离排序并逐个仿真验证稳定性选出 `g*`；抓持后将手物视为刚体，用关键帧物体相对变换 `T_{o}^{t→t'}` 生成末端目标经 motion planning（cuRobo）规划轨迹。
   - **综合数据增广（§III-D & Appendix A.2）：** 物体位姿、物体尺度 `[0.8, 1.2]`（**关键发现：保持原抓取与运动、仅调手指开合**，重生成抓取反而因跨示范监督不一致而掉点）、相机位姿、物体点云观测噪声（**原文正文与附录参数略有不一致**：§III-D 写随机移除 30% 点并给法向加 30% 扰动；Appendix A.2 写保留 85% 点并重采样 15% 沿法向加 `σ=0.015` 高斯噪声）。
2. **评测结果（§IV）：**
   - 100 个短时任务 4D 物体轨迹重建（Table I）：TA+PCR 11%、VGGT+PCR 32%、TA+RANSAC 38%、DA3+PCR 45%、ST2+PCR 76%、**ST2+FPose++ 82%**。
   - 6 任务仿真数据质量对比（每视频增广 100 条训练 DP3，Table II）：Put Cup / Grapefruit / Fruits / Pour 均为 **100%**，Pot **78%**，Stack Cups（6 杯金字塔）**52%**；对比 RigVid（96 / - / 100 / 50 / - / -）与 DexMan（94 / 98 / - / - / - / -）。
   - 长时程与工具任务展示（§IV-C）：Make-Beverage、Cook、Cut-Apple、Stack-Cup。
   - 零样本真机部署（§IV-D）：双 UR5e + XHands + Azure Kinect，4 个元任务（Place Apple / Place Potato&Pepper / Place Pot / Pour Water）；消融证明去掉尺度增广、按缩放重生成抓取 (`regen grasp`)、去掉点云噪声均显著下降。
3. **运行时间与自动过滤（Appendix A.3 & Table III）：** 单段 5 / 10 / 20 s 视频耗时 **173.1 / 201.1 / 256.6 s**（3D 生成固定 ~61 s，候选筛选 ~29–33 s，按视频长度线性增长主要在深度/手姿/分割/子任务分解）；可可选用 Qwen3-VL 对比任务描述与仿真回放视频做自动过滤。
4. **局限（§V & Appendix C）：** 仅支持刚体（SAM3D 假设）；不支持移动操作；长视频因模块串联误差累积常需人工修正子任务或重建；不支持复杂手内操作（遮挡严重）。

## 对 wiki 的映射

- 主实体页：[DexImit](../../wiki/entities/paper-deximit.md)
- 官方项目页归档：[deximit.md](../sites/deximit.md)
- 官方仓库归档：[deximit-open.md](../repos/deximit-open.md)
- 线索来源：[wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md](../blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md)
