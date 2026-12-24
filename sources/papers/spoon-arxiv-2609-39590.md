# SPOON: Towards Coherent Compositional 3D Scene Generation from Uncalibrated Multi-view Images

- **原文：** [arXiv:2609.39590v1](https://arxiv.org/abs/2609.39590v1) · [PDF](https://arxiv.org/pdf/2609.39590v1) · [HTML](https://arxiv.org/html/2609.39590v1)
- **作者：** Guibiao Liao、Mochu Xiang（共同一作）、Heng Li、Ken Deng、Zijie Wang、Guanbin Li、Ping Tan、Shenghua Gao、Yizhou Yu
- **机构：** 香港大学（University of Hong Kong）、深圳河套研究院（Shenzhen Loop Area Institute）、香港科技大学（Hong Kong University of Science and Technology）、中山大学（Sun Yat-sen University）、超忆（TranscEngram）
- **日期：** 2026-09-30（v1）；核对 2026-12-24
- **许可：** arXiv perpetual non-exclusive license（不是代码许可）
- **核对范围：** 17 页 PDF 全文、§1–6、附录 A.1–A.5、式 (1)–(14)、算法 1、图 1–8 及图注、表 1–5、参考文献。未逐篇通读所引用的第三方研究。核对 arXiv 版本记录、官方会议日程、公开资源入口；OpenReview 另行说明。
- **通读：** 已完成

## 会议与开放性核查

arXiv 记录只有 2026-09-30 v1，PDF 页眉为 Preprint，没有 ICLR 录用信息。官方 [ICLR 2027 CFP](https://iclr.cc/Conferences/2027/CallForPapers) 列最终决定日 12 月 16 日；这只能证明计划日程，不能证明具体论文录用。[OpenReview 论坛](https://openreview.net/forum?id=M40vxoReQo) 的可检索入口来自 [第三方评审镜像](https://acceptodds.com/papers/iclr2027-23863)，镜像显示 12 月 5 日 AC 推荐接收，但没有独立可核实的正式决定。官方论坛返回浏览器验证页，官方 API 的 note/forum 查询及 PDF 入口均返回 403，云浏览器会话也未能启动。因此未能核对评审回复所提新增补充实验与最终录用，本文仅按已读的 arXiv v1 引用，不能标称 ICLR 2027 已录用。未联系作者。

arXiv 标题、正文、公开索引未给 SPOON 官方独立项目页、实现仓库、权重或训练/评测脚本。按完整标题、作者、缩写检索 GitHub 和项目页后仍没有经作者绑定的可运行代码入口；同名项目与基线代码不能作为本工作实现。未核实到开放代码许可，不执行仿真或 GPU 复跑。

## 阅读归档

1. §1–2：生成器在 canonical object frame 中恢复独立形状，再估计各视图相机相对位姿；单视图预测受遮挡、截断和尺度歧义，即便形状融合，位姿会在共享世界坐标中互相矛盾。与把物体直接生成在 scene frame 的方式不同，本工作保留 canonical 先验，在推理阶段组织其放置。
2. §3：SAM3D 的第一阶段联合预测 shape/pose velocity 进行 rectified flow，pose 变量含旋转/平移/尺度；第二阶段细化纹理和几何。MV-SAM3D 汇聚多视图 shape velocity 至共用轨迹，pose 轨迹仍逐视图。本文使用同一 underlying object generator，不提出新的生成骨干。
3. §4、图2、Alg.1：输入 V 张未标定 RGB 和跨视图对象实例掩码，VGGT-Omega 恢复每视图点图、内参 K 和 world-to-camera 外参 E；输出每对象 canonical 形状/高斯表示与 object-to-world Sim(3) 变换。观测掩码不是本文自动产生，基准使用提供的实例掩码。
4. Guide（式5–8、13–14、A.2–3）：聚合 mask 点至世界点云 Pw，从当前 shape latent + (1-t) × fused velocity 估干净端点，再解码 occupancy、采样 canonical 表面 Pc；两个点云各自居中、等方归一化并对齐 up axis，剩余 yaw 用 coarse-to-fine 搜索最小 trimmed nearest-neighbor RMS（保留最低残差 85%）。RMSE <0.15 且至少 4 个有效视图才接受并缓存 bridge；不满足则回原 pose flow。用 E_v 与 bridge 的逆变换形成 canonical 相对相机 pose，经 encoder 得几何端点；保留从线性 flow 估计的噪声端点，按 t+ 构造 reference，再与 Euler base 融合。引导强度 0.8，自 t=0.6 开始。
5. Route（式9–10）：世界点云 voxel downsample 后用 K、E 重投影出预裁剪掩码。F=投影范围入画比例，C=真实观测掩码覆盖画内投影的比例，S = 1[F>=0.5] × F^2 × C；选最高 S 的单一 view，将其 object-to-camera 变换经 E^-1 转 world。这是可观测性代理，不是已校准误差或几何真值。图5的示例选 View2（0.496）、View1无效、View3截断（0.410）。
6. Reconcile（式11–12、A.3）：每对象增量 Sim(3) 左乘初始放置，初始化 identity；用显式 camera Jacobians 的可微 Gaussian rasterization，joint 优化各对象放置与 camera pose（AdamW，3e-3 和 1e-4）。损失包括 photometric 与重建深度的正则项（指数深度差的 mask L2）；不更改 canonical 物体几何，不包含物理接触约束。类比 BA，不依赖显式点/特征对应。
7. §5.1、A.3：单张 H100；ARSG-110K 和 MIDI-3D-Front 提供场景及物体 GT；在预测位姿保留的情况下计算场景/对象 CD、F-Score（阈值0.1）及 3D bounding box volumetric IoU。多视图两方法都用 VGGT-Omega 的 world gauge，再拟合一个对场景全局统一的 Sim(3)（预测 camera centers 对 GT），MV-SAM3D 使用初始相机、本方法使用 reconciliation 后相机。无逐对象 GT 对齐。评测含 GT 全局对齐，不能把 CD 当绝对米制误差；输入相机外参未标定也不等于无需实例 mask。
8. Table1，四视图 ARSG 上 MV-SAM3D→SPOON 的 (CD_S,FS_S,CD_O,FS_O,IoU) = (0.063,82.37,0.113,69.48,0.585)→(0.055,87.08,0.093,78.02,0.662)；CD 相对下降 12.7%/17.7%，IoU +0.077（相对 13.2%）。MIDI 四视图 (0.083,87.84,0.020,96.76,0.597)→(0.069,91.73,0.016,97.66,0.684)。ARSG 6/8 视图 IoU 0.695/0.723（对照0.606/0.615）；MIDI 4/6/8 均0.684，CD_S 0.069/0.070/0.069、CD_O 0.016/0.023/0.026，不是所有误差均随视图单调改善。
9. Table2：移除 Guide/Reconcile 的 routing 对照，reference view IoU0.597、largest mask0.611、max F0.598、max C0.614、max S0.617。Table3：仅优化对象 CD_S0.062、IoU0.651 → 联合对象/相机 0.055、0.662。Table4：baseline0.597、移除 Guide0.677、Route0.669、Reconcile0.617、full0.684；无 Reconcile 的 CD_O0.014 反而低于 full0.016，因此不能写所有指标均单调改善。Table5 在 MIDI 四视图、关闭 Reconcile，alpha=1/2/3 时 CD_S均0.072，IoU 0.619/0.617/0.618。
10. A.3 运行成本：四视图、五对象、单 H100，MV-SAM3D 195 s，SPOON 326.5 s，额外 Guide10 s、Route1.5 s、Reconcile120 s；额外约67.4%端到端时间，不能称实时，未核实 RTX 3070 显存/时延。原文不报告峰值显存。
11. A.4–5：图6示例对比引导前后的物体旋转，图7–8为两个基准的额外定性场景。对象仍独立生成、非显式多实例联合生成；依赖底层重建，低可见性/不完整或误配几何会放大风险。无碰撞、质量、摩擦、关节或机器人闭环的实证；生成补全不是实测几何。
12. A.1 作者声明 LLM 仅用于小幅语言编辑，不承担方法设计、实验、公式与结论。

- [详情节点](../../wiki/entities/paper-spoon-scene-generation.md)
