# MMP SGS UWLab：用任务专用 CUDA 求解器训练 UR7e 螺母旋入

- **代码：** <https://github.com/metamorphysics/mmp_sgs_uwlab/tree/1402d608c42b95da6f43e7b5cbf754b2d1691d23>
- **上游：** <https://github.com/UW-Lab/UWLab>（原评测固定 6caedf0）；[Metamorphysics 论文 2612.29337](https://arxiv.org/abs/2612.29337)；[SGS 论文 2610.12465](https://arxiv.org/abs/2610.12465)
- **通读：** 已完成
- **核对范围：** 固定版本完整 README、port_report.md、metamorphysics_acceleration.md、task_spec.md、THIRD_PARTY.md、ptxas_bug/README.md；CMake、recipe/run/score_original/transfer/export_policy、reference/evaluate_policy.py、policy.py、任务/训练/环境/物理核及 bridge 实现（重点调用路径）。原 Metamorphysics 正文附录已于前次入库通读，本次保留其归档；未独立编译 GPU、运行完整训练、下载全部二进制资产或观看视频。
- **核查日期：** 2026-12-29
- **作者来源：** 固定 HEAD 的合并提交作者为 GitHub 用户 [erwincoumans](https://github.com/erwincoumans)，README 引用 Erwin Coumans、Eric Heiden、Stan Birchfield 的 Metamorphysics 论文；该引用不是本移植的独立论文作者表。[Patrick Yin 主页](https://patrickyin.me/) 列明 UW 博士生、NVIDIA 研究实习，以及 SGS 共同一作、OmniReset 和 UWLab 软件经历。用户给出的 [Yanda Bao 帖文](https://x.com/BaoYanda/status/2137009794376720602)、[Erwin Coumans 帖文](https://x.com/erwincoumans/status/2136545983769317642) 本次网页工具无法读取，不能核实其原话或据此将 Yanda Bao / Patrick Yin 认定为移植作者。

## 原始口径

| 配方 | 样本 | 时长 | 原环境 mean actions | 原环境训练噪声 |
|---|---:|---|---:|---:|
| UWLab 发布专家 | 16.8B | 4×L40S 124h（作者曲线） | 93.0% | 94.0% |
| port seed 5 五阶段 | 0.90B | 单 5090 18.7min | 90.6% | 93.3% |
| port seed 5 前四阶段 | 0.69B | 11.7min | 89.5% | 93.3% |

同一原环境、全重力、2048 个初始状态，一环境一个回合；报告误差约 ±1.3 个百分点，源码 evaluate_policy.py 使用固定 seed 的 torch.randint 在 bank 中有放回均匀抽样，终止后不再计数。约 1% 原求解器发散亦计失败。发布专家的 94% 是带训练随机动作口径，不是 deterministic；移植均值低约 2.4 个百分点。18.7min 五阶段只完整跑 seed 5 一次，第五阶段共享 GPU，且额外脚本生成示范约 10s；前四阶段 seed 1/4 曾共享 GPU 训练，不能当同预算重复。初始 32768 状态由原环境收集，绝非端到端空数据。从同一 RTX5090 测原训练环 10–12k env steps/s，移植阶段 0.33–1.69M、平均约 0.8M（约70倍），124h/18.7min≈398倍混合硬件与算法差异，GPU-hours 496/0.31≈1600倍亦非纯引擎速度。16–19 天为假设单 5090 的外推，未实测。任务仅仿真，无该移植真机验收。

## 工程原理及边界

UR7e Robotiq 2F-85、M16 nut/NIST board；7 维相对腕姿和夹爪动作，10Hz policy、100Hz tick、800Hz physics，160步/16s。成功：螺母目标角误差 <0.025rad、XY<2.5mm、Z<1mm；策略训练输入由原 25 本体+1152 点云近似等信息改为 25+两刚体位姿各12+衍生 8+14=71，pad 72。export_policy.py 通过原始点云的固定矩阵恢复位姿，未增加原观测信息。实际在固定源文件抽取原 frame_matrix/scene_points，使用两套 128 点网格施加合成刚体变换，恢复误差分别 1.57e-15、3.90e-15（CPU／float64），不是物理或策略复现。

4096 worlds 同 5090：stock Bullet4 29,400→专用 Newton 198,900 steps/s；相同 batch 扩 16384×8 达451,300，stage 4 sweep 1,252,100、1 sweep 1,701,300。专用核一线程一世界、整 policy step 一次 launch，解析接触将大量凸包候选替换成 9–16 接触，13DoF 小稠密求解。物理仍占 79–94% 时间；CUDA Graph 在此 <1%，BF16 1.25×；排序在 16384 Newton 反而 −6%，更大并行才收益。不泛化为所有 RL/引擎。

五阶段先 1 sweep + nut inertia×40，后4 sweeps×10，再 Newton、降低 entropy、最后 65536 worlds；质量并未改变重量。脚本 bridge 生成可拾取/旋入中间状态，早停25步丢失、状态按成功率/邻域采样、全重力，不同于原 SGS 训练。直接 minibatch 行4/8倍数错位，pad72；mmp_ppo log-std head 补丁。ptxas 13.4.59 sm120 特定分支 uniform register 误覆盖，fast-math 绕开，12.8/12.9/13.4.92 仅反汇编，报告未提交。原环境实际验证前修了关节限位、指尖模型与速度限位顺序、螺栓倒角触点、板边/rim、螺纹6区两侧；仍省略部分碰撞、刚性连杆与陀螺项。凸包填平真实指垫凹槽，12 录像 episode 23%指垫-螺母接触离真实表面>1mm，13%>3mm。

## 运行与许可

CMake3.24/C++17/CUDA 13.4 测试 Ubuntu24.04 + RTX5090；固定 Bullet4 61779df8，CUTLASS v4.9.0；专用 physics 在本仓库，Bullet4 mmp_ppo、Metamorphysics path tracer 各自 Apache-2.0，本仓库 BSD-3-Clause；资产/依赖见 THIRD_PARTY。script recipe.sh→run.sh→build/train，阶段 checkpoint；score_original.sh→export_policy.py→reference/evaluate_policy.py（UWLab 原任务）。发布 005650.ckpt 与 policy.npz；文档提供 SHA256 19fe85b9a2ddc6b5f780b7aa12adb1477a39c9562c4735076664477d0dda2a36（未下载复算）。play --episodes 2048 为移植物理内评估，不等同原环境结果。公开源码可阅读，未独立 GPU 复现。

- [Metamorphysics](../../wiki/entities/paper-metamorphysics.md)
- [SGS](../../wiki/entities/paper-sgs-2610-12465.md)
- [UWLab 2.1](uwlab-newton-2-1.md)
