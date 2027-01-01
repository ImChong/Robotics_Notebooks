# MotrixSim Technical Report

- **标题：** MotrixSim — Technical Report
- **作者：** Motphys Team（谋先飞）
- **机构：** Motphys
- **类型：** 官方技术报告（HTML，持续更新）
- **链接：** https://motrixsim.motphys.com/
- **版本：** 2027-01-02 查阅；1.1 版本发布于 2026-12-24，SDK 1.1.1
- **代码：** https://github.com/Motphys/motrixsim
- **版本更新：** https://motrixsim.motphys.com/releases/
- **文档：** https://motrixsim.readthedocs.io/en/latest/
- **SDK：** https://pypi.org/project/motrixsim/1.1.1/
- **核对范围：** 通读官方中文技术报告全部十章（物理、渲染、传感器、规划、开发、Real2Sim2Real、参考文献及车辆附录），核对版本目录与 1.1 版本发布时间、公开仓库固定提交 `5ff21e99d03d29e27d70d9fa1a0224157dae7226` 的 README、安装指南、代表性 Python 示例和测试；报告图表和 README SVG 数值核对。视频仅核对报告说明；未取得底层求解器源码及原始基准日志。
- **通读：** 已完成

## 原文要点（报告方结果）

- §2.2 双指夹持的理论边界为 μN ≥ mg，N 为两指法向力总和。归一化摩擦系数为 0.98、1.00、1.10 时，MotrixSim 五秒下滑量分别为 150、0、0 mm；MuJoCo FastImplicit 为 150.9、151.7、11.3 mm。在 Franka 球、方块、瓶子三类物体、2/10 ms 两档步长测试中，六种组合均保持至 20 秒（不等于完全无滑移）。
- §2.3 斜面滚阻临界系数 0.1823 m，作者称 0.182 m 下滚、0.183 m 停稳；§2.4 Strandbeest 为 12 腿、92 连杆、36 个闭环约束，配套示例统计连接点位置残差 RMS 和最大值。
- §2.6 车辆轮胎 Magic Formula 与关节/接触约束统一求解，KIT TYDEX 32 文件、1015 工况点，峰值力系数误差中位数 <3%。0.10.1、Ryzen 7 9700X 单 worker、f32、5 ms、103 速度自由度巡航模型为 0.27 ms/步；1024 环境的 17,716 steps/s 则来自另一台 96 CPU + RTX 3090 异步节点，原始记录未公开。附录列明 MF 符号、载荷和单位。
- §2.7 MPM 每环境 1000 粒子同配置软立方体：64 env 为 37,507 vs Genesis 10,634 env-steps/s；2048 env 为 43,312 vs 37,758。刚柔双向耦合可逐子步交换或宏步累计冲量、一次更新刚体，后者需限制边界运动误差。
- §2.8 4096 env 纯物理步进（README 图）：Ryzen 9 9950X 32 线程 / EPYC 9J14 / RTX 5090 的 Go2 为 1,134,399 / 2,407,923 / 5,156,203，G1 为 661,245 / 1,355,437 / 2,939,598，Spot 为 1,150,501 / 3,105,463 / 4,164,233 physics steps/s。G1 FastSAC 同 obs/reward/算法/超参数达到 tracking score 5.34：MotrixLab 10.2 min、Holosoma (IsaacSim) 130.8 min，约 12.8×；不能当作所有任务、硬件或 BONES-SEED 全库覆盖的速度比。
- §3 PBR/SSGI + 3DGS，视觉表征与碰撞/惯性独立组织；BatchRender 32×32 tile，64/256/1024 env 批时间 6.90/23.53/87.60 ms，吞吐 9277/10880/11690 obs/s；固定 256 env 增至 128×128 tile 为 24.56 ms。批吞吐不代表单环境控制延迟。
- §4 本体/接触/几何/视觉四类观测，LiDAR CPU 峰值约 1.24 亿 rays/s（9950X/32 线程、64 env、每环境 1024×64 射线）；光轴深度 ViewZ 与射线距离不同。7.5 mm 方块压入凝胶 0.125–1.0 mm，触觉位移场对 FEM 相关系数 0.950–0.987，marker 方向余弦 0.959–0.975；中心偏差 ≤1.04 µm。RTX 5060 Ti+i5-14600KF，1024 env、64×48 网格、1 ms 步长的刚体+提取+触觉 10.8k–21.2k env-steps/s，随接触面积下降。
- §5 Robometrics 2600 题排除上游 10 道不可行目标，2590 道中 2549 成功（98.42%），成功判据 ≤5 mm、≤0.05 rad、独立碰撞检查。成功题规划调用中位数 34 ms、P98 322 ms，排除建场和复查，不是执行耗时。
- §6–7 MJCF/URDF/USD 原生加载及混用、Forge 编辑/MCP、脚本与 Editor，50 随机化场景演示。Go2 行走、G1 攀爬真机对照为官方定性演示，无公开统计成功率、全量日志或独立复现。

## 验证边界

1. 文档与示例 Apache-2.0；PyPI CPU 包 `motrixsim-core==1.1.1` wheel 的 METADATA 和 LICENSE 标明 Apache-2.0，但二进制不等于求解器源码开源，GPU/触觉和第三方资产另核许可。
2. 仓库 `pyproject.toml` 固定 1.1.1、示例环境 Python 3.13；SDK CPU 支持 Python 3.10–3.13。GPU 需 NVIDIA 驱动支持 CUDA 12.9+。
3. 本次独立 CPU 验证：Linux x86_64/Python 3.12，PyPI core 1.1.1，4 个并行 MJCF 自由落球，2 ms 步长。0.2 秒 z=0.8018381 m（理论 0.8038 m，差 1.96 mm），2 秒 z=0.04963282 m（半径 0.05 m）；按索引 [1,3] reset 后高度 [0.04963282,1,0.04963282,1] m。通过有限状态、自由落体容差、落地稳定和局部 reset 隔离断言；199 个公开 Python 示例/测试/脚本语法解析通过。未运行 GPU、完整 LFS 资产、RL 训练或真机；上述报告性能均非本次独立复现。

## 对 Wiki 的映射

- [Motrix](../../wiki/entities/motrix.md)
- [仓库归档](../repos/motphys-motrix.md)
