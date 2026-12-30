# Dexterous Manipulation Policies from RGB Human Videos via 3D Hand-Object Trajectory Reconstruction（arXiv:2602.09013）

- **标题：** Dexterous Manipulation Policies from RGB Human Videos via 3D Hand-Object Trajectory Reconstruction（VideoManip）
- **作者：** Hongyi Chen, Tony Dong, Tiancheng Wu, Liquan Wang, Yash Jangir, Yaru Niu, Yufei Ye, Homanga Bharadhwaj, Zackory Erickson†, Jeffrey Ichnowski†
- **机构：** 卡内基梅隆大学（CMU）、佐治亚理工学院（Georgia Tech）、斯坦福大学（Stanford University）
- **发表：** arXiv:2602.09013v2（v1: 2026-02-09；v2: 2026-02-11；摘要页未标会议录用）
- **原始链接：**
  - arXiv 摘要：<https://arxiv.org/abs/2602.09013>
  - HTML 全文：<https://arxiv.org/html/2602.09013>
  - 项目页：<https://videomanip.github.io>
  - 官方仓库：<https://github.com/hychen-naza/VideoManip>
- **入库日期：** 2026-12-30
- **通读：** 已完成
- **核对范围：** 通读 `https://arxiv.org/html/2602.09013` 全文（Abstract、§I–§V 含实验表 I–II 与局限）、项目页 `https://videomanip.github.io` 及官方仓库 `hychen-naza/VideoManip` 根目录、`README.md` 与 `reconstruction/process_videos.sh`；未在本地 GPU 运行重建或真机部署。

## 论文核心要点（v2 原文核对）

1. **无穿戴、单 RGB 视频重建（§III-A）：** 仅用单段静态相机 RGB 人类视频（无预扫网格、无深度、无穿戴设备、无机器人示范）。MoGe-2 估度量深度与内参；SAM 2 + MeshyAI 生成物体网格；两阶段尺度估计（GPT-4.1 粗尺度 + FoundationPose 在 `0.5×–2×` 候选缩放上最小化 SAM 2 掩码渲染误差）；HaMeR 估手网格并按 MoGe-2 关键点深度修正 `t'_z` 后重定向至机器人手；对野外无外参视频用 GeoCalib 估重力方向旋转 `R_cam^grav` 对齐世界平面。
2. **抓取接触优化与 DRO 建模（§III-B）：** 将轨迹切分为抓取段 `[t1, t2]` 与操作段 `[t2, T]`。用预训练 ContactOpt 预测目标接触图并微调手姿态消除穿模/悬空；重定向后训练 D(R,O) 稠密点到点距离矩阵预测模型，通过多边定位（multilateration）与优化求解相对物体的目标抓取 `q^grasp`。
3. **单视频扩增与 DP3 策略（§III-B）：** 用 DemoGen 对单条重建轨迹施加一致 `SE(3)` 空间变换，合成最多 1,000 条示范训练 DP3 策略（动作 `Δq`）。
4. **仿真抓取实验（§IV-A，Table I）：** IsaacGym 18-DoF Inspire Hand，20 类物体（每类 1 段 3–6 s 视频，300 步 6 方向 `0.5×质量` 扰动、位移 `<3 cm` 判成功）：无 ContactOpt 30.7% → **加 ContactOpt 63.75%**（15 个成功物体均值 82.13%）；对 5 个失败物体各增补 2 段多视角视频（共 30 段）后，这 5 类从 8.6% 升至 40.8%，总体达 **70.25%**（Hand Bag 仍为 0%）。
5. **真机操作实验（§IV-B，Table II）：** 7-DoF xArm + 4 指 LEAP Hand + ZED 相机（FoundationPose 估位姿），7 任务各 10 次试验：
   - 场景内视频（3）：Pour Tea 8/10、Close Drawer 9/10、Pick&Place Can 5/10（22-DoF 含手指释放；其余任务 6-DoF 腕增量）
   - 野外视频（4）：Pour Tea 7/10（去重力对齐降为 0%）、Hang Hat 6/10、Screw Bulb 4/10、Move Jenga Box 5/10
   - 总体平均成功率 **62.86%**，对比 LVP（47.0% 推算，论文摘要表述为高出 15.87 个百分点）与微调 π₀.₅-DROID（仅 0–1/10；因主要在夹爪预训练且假设物体已抓持起点）。
   - DemoGen 消融（Pour Tea，15 个扰动目标位置）：合成 1 → 1,000 条，成功率 **1/15 → 13/15**。
6. **关键近似与局限（§IV-B & §V）：** 真机闭环时物体点云常被大尺寸 LEAP Hand 遮挡，故假设抓持后手–物相对变换固定；多阶段视觉管线误差叠加（目前依赖近似第一视角静态相机录像）；不支持动态相机；缺少自动重建校验过滤模块。

## 对 wiki 的映射

- 主实体页：[VideoManip](../../wiki/entities/paper-videomanip.md)
- 官方项目页归档：[videomanip.md](../sites/videomanip.md)
- 官方仓库归档：[videomanip.md](../repos/videomanip.md)
- 线索来源：[wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md](../blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md)
