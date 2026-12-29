# Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning

- **类型：** paper / robot learning
- **版本：** arXiv:2603.15789v3（2026-04-02），ICLR 2026
- **作者：** Patrick Yin、Tyler Westenbroek（共同一作）、Octi Zhang、Joshua Tran、Ignacio Dagnino、Eeshani Shilamkar、Numfor Mbiziwo-Tiapo、Simran Bagaria、Xinlei Liu、Galen Mullins、Andrey Kolobov、Abhishek Gupta
- **机构：** 华盛顿大学（University of Washington）、NVIDIA、微软研究院（Microsoft Research）
- **论文：** https://arxiv.org/abs/2603.15789 · https://arxiv.org/pdf/2603.15789v3
- **项目页：** https://weirdlabuw.github.io/omnireset/
- **代码：** https://github.com/UW-Lab/UWLab；[当前发布归档](../repos/uwlab-newton-2-1.md)
- **核对范围：** 25 页 PDF 文字层，§1–8、参考文献、附录 A.1–A.4，表1–2和图注；重点核对成功率定义、频率、动作与部署口径。未逐帧观看视频或独立训练。
- **通读：** 已完成
- **入库日期：** 2026-12-29

## 机制（§3）

用户定义目标物、目标配置集合和工作空间；原论文先采样1000可行抓取点、施加小扰动得到近目标偏移，再生成 Reaching、Near-Object、Stable Grasp、Near-Goal 四类初始状态；碰撞过滤与仿真稳定后缓存 GPU，训练从其并集均匀抽取。状态之间没有预设顺序或示范路径。PPO 采用非对称 actor-critic、5帧历史和特征相关探索噪声。奖励统一但非纯稀疏：成功、物体目标距离、末端接近、动作平滑、非法状态终止；附录 A.1 权重分别含 success 1、reach/dist 0.1、异常 100。

## 评测（§4–5、表1）

六项任务：桌腿旋拧、抽屉装配、插销、方块堆叠、贴墙重定向、纸杯蛋糕放置。Hard 扩大初态和目标随机范围，各策略按任务训练；四腿桌另依赖脚本切换四个策略。100示范基线为 BC-PPO、DeepMimic、Demo Curriculum。并行环境 2048–65536 消融表明近目标达到并不代表可从 reaching 完成整任务。

| 指标 | 插销 | 桌腿 | 抽屉 |
|---|---:|---:|---:|
| 状态专家仿真 | 94.97% | 93.94% | 89.60% |
| RGB 学生仿真 | 55.45% | 43.69% | 84.00% |
| RGB 学生真机 | 85.37% | 56.36% | 15.38% |
| 真机首次成功 | 21.95% | 43.64% | 5.77% |
| 真机成功/分钟 | 1.49 | 0.63 | 0.31 |
| 真机100示范 BC | 2.44% | 1.82% | 1.92% |

原论文三视角 D455/D435/D415 224×224 RGB；80k 仿真轨迹离线监督蒸馏，ResNet18 + 4层512 MLP、5帧、均值动作推理。10Hz 相对末端位姿与夹爪，底层500Hz力矩 OSC；总延迟约40ms（传感30、处理5、推理5），人为加至60ms 表现抖动。A.3.9 4 L40S 的原始 RL 训练约8/16/24小时，另有参数课程微调；A.3.11 蒸馏约350k迭代、H200两天。A.4 连续运行含卡住后自动松夹恢复，固定件脱离的试验排除；41/55/52条轨迹，需避免把成功率解释成一次抓取成功。

## 发布变更与局限（§6、A.3–A.4）

原论文 PhysX 模拟、系统辨识和动作幅度课程用于迁移（并非完全无课程或无奖励）；抓取采样质量、复杂非凸物体、双手任务、感知迁移仍开放。UWLab 2.1.0 将 reset proposals 改成脚本、物理改 Newton MJWarp、三相机离线蒸馏改为两相机在线 RGB DAgger；发布仿真表不可覆盖论文真机表。详见[版本归档](../repos/uwlab-newton-2-1.md)。
