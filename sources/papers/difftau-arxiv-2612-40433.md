# DiffTau: Gradients Through Hard-Contact Events via Saltation Matrices for Both Actor and Critic

- **作者：** Xiaoyong Zhang、Xiyan Liu、Guoyong Mao
- **机构：** 浙江大学（Zhejiang University）
- **原文：** <https://arxiv.org/abs/2612.40433v1>
- **PDF：** <https://arxiv.org/pdf/2612.40433v1>
- **HTML：** <https://arxiv.org/html/2612.40433v1>
- **项目：** <https://difftau.github.io/>
- **核对范围：** 2026-12-27，当前 arXiv v1（2026-12-24），全文 §I–VI、公式 (1)–(13)、算法 1、表 I–III、图 1–8 正文与图注、附录 Hyperparameters and Sensitivity、参考文献；项目页 HTML 方法、接触示例、结果及资源入口。未重跑作者训练或播放所有视频。
- **通读：** 已完成

## 原文摘记

- §III：混合状态 x=(q,v,u,z)，每个周期 u 保持，z 积分平均奖励；接触点为离地、粘着、滑动。guard 首次为零触发事件；触地施塑性库仑冲量，其他事件状态连续。Saltation 跃迁矩阵 Ξ=D_xR+(F^+−D_xR F^−)D_xg/(D_xg F^−)，反向用 Ξ 转置。固定事件时间只保留 reset Jacobian，误差不会仅因步长缩小自动消失。
- §IV-A–C：JAX 双精度模拟中试做 RK4 子步；事件环境 stream compaction 进入容量 C 的缓冲区，用 Illinois regula falsi 加二分保护求 guard 首根至 bracket <10⁻¹⁴ s，余下环境下一轮继续；超多事件则细化子步且此步不进 actor 梯度。记录接受/等待/事件、τ、guard 与模式，反向固定长度重放不再做 root search。用前向值为零的 stop-gradient 修正 (7) 恢复隐式事件时间导数；事件前后流长度分别随 τ 变化，自动微分等价 Ξ 而无需显式构造。条件为横截 guard（非零时间导数）；精确针对同一数值轨迹的事件顺序。触地速度/力跃变，滑转粘摩擦力跃变；粘转滑仅当静摩擦大于动摩擦时力跃变，离地约束力趋零，连续流 Ξ=I。数值积分剩余误差仍依赖其事件时间。
- §IV-D–E：SHAC 风格 actor 用 tanh(均值+状态无关可学习标准差×高斯噪声)，H 步短轨迹反传，尾项∇V_target；每个状态伴随同时成为 critic 状态导数靶。critic TD(λ) 标量目标方差归一化 + β 倍梯度误差按靶平方范数归一化；梯度靶在归一化观测上求，超过中位范数 3 倍即缩小；actor 动作伴随超过批中位数 ρ 倍裁剪。额外代价是 critic 二次微分而非额外 rollout。
- §V-A：SHAC 平面 HalfCheetah，9 接触点，静动摩擦均 1，奖励前进速度−0.1||u||²；60 Hz 控制、16 RK4 子步、episode 最长 1000 步，躯干俯仰超过 90° 训练提前终止；全部方法使用自建硬接触 JAX 模拟器，不是直接在 MuJoCo 上训练。PPO/SAC 只用奖励，SHAC 为该模拟器下固定事件时间版本。各方法独立调参（64 配置×2 seeds，前四配置再测 8 seeds），独立 16 seeds 训练，最终固定 100 初始态、确定性动作，IQM + 95% bootstrap CI；训练曲线为 20 固定初始态。
- §V-B：3508 个事件的时间导数误差各类型中位数≤2.0×10⁻⁸；16 步窗口方向导数对双精度中心差分中位相对误差≤5.8×10⁻⁸，完整事件时全部测试窗口≤1%。固定 τ 时 99% 窗口误差>1%，33% 方向导数反号；仅触地 99%/25%，加滑转粘降至 4.3%（静动摩擦相同）。若静摩擦=1.2×动摩擦且不重训，省粘转滑（同时省离地）仍有 85% 窗口误差>1%。有限差分参考须邻近扰动尺度结果差≤0.1%；Fig.4a 仅 347/512 事件序列不变环境。
- §V-C–E、Table II：百万 samples（1 环境 1 控制步一次）后 IQM DiffTau 8114 [8093,8118]、SAC 7478 [7237,7688]、PPO 6283 [6053,6547]、SHAC 5504 [4906,6135]；DiffTau 82k steps 到 PPO 终值（约12倍样本节省），279k 到 SAC 终值。critic 不拟合导数时 all-event 342k 才到 PPO 终值（约4.2倍），终值 7939 [6402,8025]。相同配置 actor+critic 固定τ/仅触地/全部事件终值 5902/7852/8114。每 run 四 CPU 核、双 AMD EPYC 9455 主机上百万步耗时 DiffTau 93.3min、SAC 81.9min、PPO 38.5min、SHAC 75.1min；到 PPO 终值 DiffTau 13.5min=35% 全 PPO run。不是总训练时间普遍减少12倍。
- 附录 Table III：DiffTau 8 并行环境/H=16，actor/critic 独立 MLP 400,200,100 ELU+layer norm；学习率 5.9e-4/4.1e-4，γ=.981、TD λ=.965、target smoothing .914、初始 log std −2.95、ρ=10、β=.69、步长 RMS 限制 .079 随学习率衰减；critic 8 epochs，4 minibatches。Adam moments .7/.95。Fig.8 不重新调参的单一配置 2–16 环境与 H=8–32 的中位回报 8047–8133，非任意并行规模都验证。
- §VI：对已发生事件的序列梯度有效，不能自动给出未发生接触分支梯度；仅平面点接触仿真，不含三维人形面接触与真机。“exact”指所建模拟器轨迹数值导数，不是实际机器人动力学正确性的保证。

## 开放核查

见 [DiffTau 项目归档](../sites/difftau-project.md)。项目页面有可交互落体说明、模拟视频和表格，没有训练源码、checkpoint 或数据集入口。2026-12-27 搜索项目名及作者未找到可核定的官方训练仓库。

## 对 wiki 的映射

- [DiffTau](../../wiki/entities/paper-difftau.md)
