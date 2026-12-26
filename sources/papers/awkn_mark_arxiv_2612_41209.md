# AWKN-Mark: A Stage-Level Benchmark for Whole-Body Humanoid Loco-Manipulation with Real-to-Sim Validation

- **类型：** paper
- **作者：** Haoyin Fan、Yifan Zhang、Xu Yang、Zilong Huang、Xianyu Shu、Longtao Zeng（共同核心贡献者）等，Xuanyi Li 为项目负责人；EngineAI、南开、Harvard、中科院自动化所、北大、清华、复旦、港大。
- **原文：** <https://arxiv.org/abs/2612.41209>
- **版本：** arXiv v1，<https://arxiv.org/html/2612.41209v1>
- **项目页：** <https://engineai-robotics.github.io/Awaken/awkn-mark/>
- **训练及接口代码：** <https://github.com/engineai-robotics/Awaken-HI>（模型项目仓，不是完整评测仿真器）
- **数据：** <https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 原文完整 HTML §§1–6、附录 A–C、全部 17 个编号表（含 11a/b 两子表），正文公式、图题与引用列表；未逐个视觉复查所有原始插图或通读每份引用论文。另核对官方 AWKN 项目与评测申请页、HF 数据卡、许可、57D schema、文件元数据、Awaken-HI 当前 README、专用训练/接口源码及模型卡。
- **对应详情：** [AWKN-Mark](../../wiki/entities/paper-awkn-mark.md)

## 精读记录

1. 43-DoF T800 Pro，18 任务包括 12 人工搭建与 6 真实空间 3DGS 重建；62 阶段，PICO/GMR 遥操作，左右手独立开闭；论文 1,800 示范 972,320 双目对，排除异常 5 条后实际 1,615 训练、180 held-out，数据发布版本 1,795/968,852 帧。动作 30→50 Hz 重采样至共享全身跟踪、腕/手控制。
2. 每步根据仿真特权状态判定物体空间关系、接触、保持等当前阶段物理标准，达标时弃用未执行动作、立即换指令推理；物理状态连续。后续条件可能阻断、撤销先前阶段积分或直接失败。全任务成功率和终止阶段分数不同；同成功率 61 对中 48 对阶段分数不同，零成功 40 对中 33 不同，7 对差异 ≥10 分。
3. 6 方法 × 18 任务 × 2 分布 × 20 matched starts＝4,320 simulation rollouts。五学习策略相同 1,615 条训练、AdamW 40k 更新、batch32、seed42（初始化/更新参数/算力并不相同）；Awaken-RUA 每任务 128 探索 episodes 产出固定 Python controller，评测时没有 LLM 调用，探索不计进 4320。ID/OOD SR 分别 RUA 85.00/59.17、HI 60.56/42.78、WB-WAM 52.78/35.83、π0.5 45.56/33.61、Ψ0 28.61/22.22、GR00T 24.72/17.78。OOD 主要起点扰动，长任务学习策略均 ≤15%；按先前阶段最终保留积分的 eligible 样本聚合，place/release 掉 23.4pp、grasp/setup 掉22.0pp、approach/align 掉1.3pp，不能解读无条件成功率。
4. 附 C 分离图像观测 replay 与命令 replay；LiDAR 地板残差 p95 5.05mm，500Hz 真机日志拟合 25 身体电机 8ms 延迟（4个物理步，2ms），手腕10ms+7.3–10.6ms一阶滞后，手闭合0.9s lockout；同一 WBT 录制反馈输出 RMSE 0.001°（不是物理轨迹精度），30→50 重采样在12段无接触 simulated feedback 窗口关节 6.76→1.73°、腕59.2→12.9mm；44 held-out 手事件闭合阈值时差187.9→6.7ms。
5. 对齐不是拟合成功率：78 matched starts sorting，实机69/78、标定仿真62/78、未校正相机70/78却杯子投影纵误差1.2→17.4 px；取消共享五步 action prefix 62→4，旧WBT 62→11，锁腕62→17。38对比较用未校正双侧精确 McNemar p；跨任务货架小样本11个 Bonferroni CI 都跨0，方向不确定。
6. 独立 real-to-sim 固化仿真后用不改真机部署权重的 Awaken-HI 与 GR00T（后者完全留出校准）。3 完整任务＋货架4阶段段落，各环境各模型每组10次＝280 trials。等权四任务八配对 r=.902/MMRV=.0625；HI 每任务差≤10pp；GR00T sorting 真6/10、仿1/10。7/8 仿真低估；4 个货架段落均值非连续完成概率；两政策在每项任务顺序一致，但样本太少不能保证接近策略或交叉排名。改为 7 组等权 r=.893/MMRV=.079。
