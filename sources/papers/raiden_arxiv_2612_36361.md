# Raiden 2.0：论文原文归档

- 原文：[arXiv v1 PDF](https://arxiv.org/pdf/2612.36361v1) · [HTML](https://arxiv.org/html/2612.36361)
- 标题：Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs
- 作者：TRI Raiden Team，Toyota Research Institute；论文作者名单见 p10（Anthony Liang、Isabella Huang、Shun Iwase 等）；日期 2026-12-21，arXiv 提交 12-22，许可为 arXiv 非排他许可（不是代码许可）。
- **通读：** 已完成
- 核对范围：PDF 33 页，正文 1–8、附录 A–G（工具、模拟、数据、物理拟合、基线、训练、补充结果）、表 1–11、图 1–10（图注及关键表值）、作者列表及参考文献。
- [项目页](https://raiden.tri.global/) · [源码与发布核读](../repos/raiden.md) · [官方文档](https://tri-ml.github.io/raiden/)
## 核心事实
工具一套 CLI 支持物理双 YAM 或模拟 backend。真实站两 6DoF 串联臂、左右各夹爪、四相机（scene、ego、双腕），30fps 图像、100Hz 目标关节记录（实际约98Hz）。FiDex 固定 ArUco 基板每次会话校验外参，另支持 ChArUco；深度可事后由双目复算。主从、SpaceMouse、VR、HG-DAgger；LeRobot 3.0/2.1 输出，实测关节插值、命令保持。
九个任务、三站、31种独立物体、每任务200成功示范（1800/22.4h，均45s），1587 主从、213 SpaceMouse；HangMugs、SortUtensils、PlaceTeaBagInTeapot、MakeCoffee、ToastBread、BuildSprinkler、BikeRotorToolUse、CleanUpSpill、SweepBeans。
场景手工扫描/CAD清理、称重、Gaussian splat房间，MuJoCo 4.0柔体，Cycles/Filament/OpenGL三渲染器。物理先开环重放/单接触台架，再用10 dev IC闭环选物理合理参数；真实关节约117ms，模拟53ms，加60ms延迟；软初触使细餐具弹出45→3%；夹爪仍刚体碰撞，渲染软变形与其物理是不同层；按任务调接触参数/公差，螺纹约束替代齿形碰撞。触觉 OpenTac 支持采集但未集成到 twins，不能宣称 benchmark 已有触觉策略。
## 评价协议与数字
每任务50 ID +50 OOD 初始条件（IC）库，每策略各抽35；ID 来自示范95% KDE区域，OOD 关键物体离示范至少 kτ（k1–2，τ1.8–3.1cm）。5策略×9任务×35×2=3150真机 rollout，模拟重复同 IC 3150。真实人工复位、按任务 rubric 每阶段 yes/no 评分；sim 特权状态按同 rubric 自动评分。success 要所有阶段完成，progress 为完成比例。每任务在5策略的平均 progress 上计算 Pearson r 和 MMRV，再等权平均任务。ID r0.82（90% bootstrap 0.72–0.85）、MMRV0.078；OOD r0.86（0.78–0.88）、MMRV0.042；正确排序策略对86/88%。不是逐 rollout 相关、也不是成功率相关。排除 dev 的 ID r0.83，25–30 IC/任务；OOD 未参与调参；ASPIRE 从未用于调参。正文引言另报0.78，未给同一口径，采用 §7.1/表11。
按任务平均 progress 排序真实/模拟一致 Flex-π>π0.5>Cosmos3-Edge-Policy>ASPIRE>Foundry；绝对 success 排名不同。表11 ID 真实/模拟 success/progress：π0.5 27/63 对13/54，Foundry 5/38 对2/29，Flex-π 43/75 对14/60，Cosmos3 14/58 对1/39，ASPIRE 20/39 对8/32；OOD分别16/46 对7/37、1/19 对0/16、34/67 对11/49、5/42 对0/25、16/34 对3/23。模拟 progress 约为真实的67–86%（OOD 60–84%），不宜跨任务直接比较绝对分。四任务渲染消融进度61.3% Cycles→55.9% Filament→47.6% OpenGL；相关性0.88–0.91（补充说明只有三任务有真机对应比较），默认配置 Flex-π / π0.5 极小逆序，非九任务全局实验。
## 训练与蒸馏
4个习得策略先用 ABC-130K/MolmoAct2 YAM 约163k episodes、4.3k小时（混合权重各异），再用1800真实示范10 epochs；ASPIRE 用 GPT-6.2 Astra coding agent / SAM3 / RGB-D / IK，无示范训练，360s model+motion时限。π0.5 14D关节 chunk32 10 flow steps；Foundry chunk19、10步，前8执行；Cosmos3 Nano16B chunk32、2步，前16执行；Flex-π 6B EE pose chunk32、4步、完整执行，无视觉未来生成。主试验政策未在仿真协训，但模拟环境人工拟合。
SortUtensils 额外实验：从不重叠测试 OOD bank 的初始条件生成 ASPIRE 成功仿真轨迹，π0.5 同多任务 checkpoint、同训练步数，真实40 OOD IC每模型；real-only 5/40=12.5% → real+sim 12/40=30%，progress43→68%，sim8→30%；真实教师46%，成功回合中位32s vs288s（9×，不是推理速度）。仅此一任务、一 teacher/学生。Figure4 STEP 90%比较，非所有结果独立显著。完整仿真自动建模、触觉、跨站迁移、真机自动评分均未证明。
