---
type: source
title: "EmbodiChain: Generative Simulation and Model Learning for Physical AI"
arxiv: "2612.18550"
url: https://arxiv.org/abs/2612.18550
accessed: 2027-01-02
---
# EmbodiChain 技术报告 v2

- **原文：** [arXiv:2612.18550v2](https://arxiv.org/pdf/2612.18550v2)（2026-12-24，59页）；[项目页](https://dexforce.github.io/embodichain-site/en/)。
- **作者：** DexForce 集体署名；附录 A 按贡献列出 33 人，作者元数据与附录的 Ruiyi/Runyi Zhao 拼写有差别，按 arXiv 元数据记录，不据此创建第二个人。
- **机构：** DexForce、香港中文大学（深圳）、中山大学、香港城市大学（东莞）、清华大学、西北大学（Northwestern University）、香港理工大学、南方科技大学（附录 A）。
- **代码：** [EmbodiChain](https://github.com/DexForce/EmbodiChain)；[源码与版本记录](../repos/embodichain.md)；[四球视频记录](../videos/embodichain-gs-world-ball-demos.md)。
- **核对范围：** 59页全文，§1–6、表 1–22、图 1–35 与补充图 S1–S6 的文字/表格及图注、参考文献、附录 A（署名）、B（运动技能、时序）、C（传感器）、D（资产许可）。PDF 局部字体/字典解析告警，但全部59页文字均可提取，未声称逐图像像素复核。当前代码 pinned 11b7f09a，另核对官方 Physics/DexUni/Runtime Qualification/Sensor Backend Support/Licensing 文档与具体公开入口；未安装运行专有引擎。
- **通读：** 已完成

## 核心机制
- §3.1 DexSim 是数值仿真和渲染 SDK，Arena 独立状态及索引，同步已完成物理快照、相机独立采样，不能拿渲染 FPS 当控制频率。DexUni Composed 按场景选择 articulated–VBD/MPM，刚体与关节用 MuJoCo 动力学，VBD/AVBD、MPM、DFSPH 各有适用范围，单向/双向反馈取决于配置；CHA 统一仿射刚体与粒子坐标做隐式耦合力平衡，不是所有物理都可微。
- 渲染：光栅、FastRT、OfflineRT、3DGS、Gaussian-mesh 混合光照；固定局部高斯几何下有图像一阶梯度，可优化姿态、透明度、球谐系数和相机。14 类基础传感器含深度、关节/惯性、射线、接触及触觉；模拟压痕负载和 native impulse 不等同，必查 validity/mask/duration。
- §3.2 Task Program YAML→AST→绑定角色/控制组→Atomic Skill→测量完成条件→有限重试。附录 B 九类 IK、四种规划后端、16个技能；到达位姿并不保证物理抓取、倒液或碰撞安全。§3.3 Real2Sim/Gen2Sim 共用 Asset、Scene、Task、Expansion Engine；仿真检查通过才算有效示范，候选/成功/写盘计数分开。改变光照可以复用同个物理 rollout；变动力学/动作必须重新 rollout；物性估计是建模假设。
- §3.4 ODS streaming L1共享、L2缓存，保护写入与 ACK；DAgger 保存实际执行前观测的专家标签，且轨迹组固定策略快照。PPO/GRPO 用前向采样；APG/Actor–Critic 通过可微 rollout 计算解析策略梯度、区分终止与截断；RWM 模型训练阶段与策略更新阶段分离。NeRD、RWM、RigidFormer、LeWM 和 WorldParticle 的任务与输入不同。GS-World 组合 NMG、未发表 NDM 与可微渲染，执行模型可不同于预测模型，需对齐状态、坐标、时间和动作语义。

## 关键评测
| 项 | 报告值 | 限制 |
|---|---|---|
| §4.1 图20 | 256相机、640×480、RTX PRO 5000，加玻璃与纹理 2842±41 对1275±4 RGB-D帧/s，约2.23× | 静态批渲染，三进程、同RR预设但着色分辨率未校准，不是 RL 训练吞吐 |
| 表7 | Garden 留出24视角 PSNR27.60/SSIM0.8717 同gsplat；Nyx22.78/0.8199 | Nyx 每一测试 batch 的主机RGB吞吐更高；光照对比缺新光照实拍真值 |
| 表8 | 四层布料14.653±0.317 vs 53.748±1.419 ms/step，减少72.7%；20mm判据5/5 vs0/5 | 相同材料、运动、10子步，不同迭代预算；无相机；五独立保留运行 |
| 表8 | 软块转移每步更快，但含初始化54.19 vs49.13s | 袋子97.5%减时是单轨迹且不同控制/求解预算，不能作为普遍加速；4096线缆环境部分优势反转 |
| 表9 | FR3 FEP 105252±12572 targets/s vs cuRobo77379±155，batch256 | 无碰撞检查；只FR3同测试集 |
| 表10 | RoboTwin50/50，RoboDojo39/42标准+7/7布局+1/1 DLC，RoboSyn10/10 | 覆盖不是首次成功率，也非无人干预 |
| 表11 | 五个 Real2Sim 案例 216.4–357.1s vs 818.1–2072.2s | 硬件、准备/交付口径不同，不能推理纯模型加速 |
| 图29 | PushCube BC72.67%，ODS continuous86.93%，ODS+DAgger98.00%；StackCube63.04/82.72/97.73% | 数据规模、重放及监督共同改变 |
| 表12–13 | G1 9×128=1152试验每种子全部存活；PRO5000 G1 rough 119.7k vs112.4k训练env-steps/s；A100 40.8k vs44.0k | 4096并行、24步、两反序运行；奖励未必更高，真实硬件未验证 |
| 表16 | G1学习动力学 seed0，40/40两方均完成；body RMSE3.539 vs3.698cm；180s全局root RMSE24.685 vs15.474cm；3.128 vs2.761h、26.33 vs18.06GiB | 训练库、未见动作泛化未经验证；不能称全面超越直接MJWarp |
| 表17 | Franka台球 48.11→4.47px模型误差；独立仿真最近距离124.46→11.16mm；抛布A/B最终留存0.69/1.13s | 单案例，不是四段新球类推广，不是真机 |
| 表18 | 引用 Sim2Real VLA CobotMagic 真机六任务17/20、16/20、16/20、8/20、9/20、7/20 | 不同任务，非 G1，来自所引用独立论文；不能等同所有引擎特性真机验证 |

附录 C 对关节编码器/坐标、IMU 重力补偿、Go2 单足峰值235N、负载腕力以及56×56税尔估计作补充。附录 D 多数资产分别有CC0/CC BY等许可，也含来源不确定资产，不能一概复用。

独立算术重算：2842/1275=2.2290；布料step减少72.7376%；PRO5000 G1训练比1.06495、A100 0.92727；表16全局漂移1.595倍、吞吐0.889倍。不是独立仿真。
