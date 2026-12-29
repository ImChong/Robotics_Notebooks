# InterHarness：Agentic Synthesis of Diverse Dexterous Humanoid Loco-Manipulation

- **原文：** [arXiv:2612.29980v1](https://arxiv.org/abs/2612.29980v1) · [官方全文 HTML](https://arxiv.org/html/2612.29980v1) · [PDF](https://arxiv.org/pdf/2612.29980v1)
- **发布：** 2026-12-18，cs.RO；核查日期 2026-12-29
- **作者：** Yufei Zhu、Runyi Yu、Yinhuai Wang、Xingyu Chen、Tao Huang、Mengyang Li、Yushi Du、Qifeng Chen、Ping Tan、Ruoli Dai、Yuexin Ma、Lei Han
- **机构：** Noitom Robotics、上海科技大学、香港科技大学、香港科技大学（广州）、上海交通大学、香港大学（据项目页作者机构）
- **项目页：** [InterHarness](https://zhuyf456.github.io/InterHarness/)
- **数据：** [yufeizhu/InterHarness](https://huggingface.co/datasets/yufeizhu/InterHarness)，具体公开边界见[归档](../datasets/interharness-g1-revo2.md)
- **核对范围：** arXiv 官方 HTML v1，摘要、§1–5、式 1–4、表 1–4、图 1–6 图注、局限和 52 条参考文献均通读。该 HTML 原文无附录；PDF 工具读取失败，未核查单独 PDF 图像版式。项目页现已链接论文和数据、完整合成代码仍标待发布。
- **通读：** 已完成

## 方法与边界

- 收录目标机体原生任务数据；每个程序包含场景采样、带参数的技能序列及目标检查。合格轨迹只收录所有适用检查均通过的结果（式 1）。
- Tool I 在浮动手上生成候选抓取，MuJoCo 中同时闭指、物体位移 ≤1 cm，并通过 12 cm 提升、1.5 倍重力、31° 倾斜和摇晃等测试。图 1 示例通过数量分别为 SMPL-X 双筒望远镜 4/455、G1 木椅 3/186、H2 落地灯 4/3240。保存稳定后物体局部腕锚点，区别于只按几何闭合。
- Tool II 每种形体各训一套稀疏跟踪器：BONES-SEED 重定向，mjlab 训练；先 SuperMimic 全参考教师，再按 AnyBody 分阶段蒸馏为躯干/双腕位姿与双踝位置条件。G1 平地脚步原跟踪偏差最高 8 cm，导入骨盆步态并做腿部 IK；楼梯使用有限弹簧阻尼助力。深蹲/坐、许多手臂动作使用运动学拼合，抓持物体随腕刚性运动。并非全轨迹无助力动力学可执行。
- 每个检查记录最坏值、帧、关节或接触对；视觉审阅仅观察渲染结果，编码代理将评论实现为数值检查，并在既有通过样本上定阈值、修程序，把检查加入全局库。人也可作为 critic。实验代理使用 Claude Code + Claude Opus 5.5/Fable 5.2；不同实例担任 critic，人工抽样统计错判率。
- 场景回放把已有机器人/手/物体轨迹放入 iTHOR 室内布局并用 Blender Cycles 渲染第三人称与头部 RGB；不是重新执行控制器或证明新场景动力学。

## 实验核对（作者报告）

统一评估器 30 Hz（非发布数据的 50 FPS）；机器人比较使用 UMR 重定向 GRAB/OMOMO，并扩展至手指；SMPL-X 用原始动捕。排除镜像轨迹。同一物体网格、不等同于同一轨迹；合成结果先筛选，基线不筛选。

| 本体/物体 | 穿透帧率（手进入物体 >2 mm） | 悬浮运输帧率（身体所有部位距物体 >5 mm） | Jerk m/s³ | Slide cm/s |
|---|---:|---:|---:|---:|
| G1 GRAB | 45.5→0.5% | 10.4→0.0% | 34→31 | 4.6→4.0 |
| G1 OMOMO | 29.6→0.9% | 34.9→1.0% | 207→41 | 22.7→0.3 |
| H2 GRAB | 46.7→0.7% | 12.3→0.0% | 32→29 | 4.6→4.1 |
| H2 OMOMO | 30.5→0.8% | 33.0→1.0% | 167→35 | 19.6→0.2 |
| SMPL-X GRAB | 52.4→23.4% | 0.6→0.0% | 36→22 | 4.6→4.2 |
| SMPL-X OMOMO | 30.8→22.7% | 11.4→0.0% | 41→28 | 3.3→3.2 |

穿透率 <1% 仅 G1/H2，不推广至 SMPL-X。Depth 为每帧物体进入身体最深点再平均；Slide 为距地 ≤2 cm 的脚平面速度。

等时长随机子采样 10 次：GRAB/OMOMO 多样性（64 聚类归一化熵）0.82→0.86、0.81→0.85；抓取数/物体 8.3→9.5、10→9；SMPL-X 独立视觉评审盲评 5.0→4.8/4.5。G1 核心对象集 8,171 rollouts、171 task sets、73 物体、54.3h；楼梯、深姿态、多室等补足到 >70h。图 4 的 11 类接触特征 15-NN purity 83.1% vs 随机标签 18.2%，并非任务成功率。六批 critic 错判率 GRAB 24→8%、OMOMO 14→4%；首次通过率 88→98%、56→72%，分母仅最终保留的轨迹（上界）。

论文不包含真机验证或下游策略训练结果；无可运行完整合成代码和 tracker 检查点。公开数据为不同时间和范围的 57.9h G1+Revo2 运动学子集，不能用论文总时长替代发布量。

映射：[InterHarness](../../wiki/entities/interharness.md)。
