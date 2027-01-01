---
type: entity
project_id: paper-wmsysid
arxiv: "2612.25700"
project: https://wenxichen2746.github.io/WMsysID/
status: complete
updated: 2027-01-02
tags: [paper, system-identification, sim2real, humanoid]
summary: "用冻结的域随机化条件世界模型拟合真机多步观测，估计动力学参数及不确定性，并用于离线校准或在线策略调节。"
original: ../../sources/papers/wmsysid-arxiv-2612-25700.md
sources:
  - ../../sources/papers/wmsysid-arxiv-2612-25700.md
  - ../../sources/sites/wmsysid.md
  - ../../sources/repos/wmsysid-web-demo.md
related:
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/sim2real-transfer-workflow.md
---

# WMsysID：基于世界模型的系统辨识与人形自适应控制 | World-Model-Based System Identification and Adaptive Humanoid Control

[论文](https://arxiv.org/abs/2612.25700v1) · [项目页与交互式 G1 演示](https://wenxichen2746.github.io/WMsysID/#demo) · [演示源码（非完整论文实现）](https://github.com/wenxichen2746/WMsysID) · [浏览器自测](https://wenxichen2746.github.io/WMsysID/test.html)

## 一句话定义

把机器人一段动作和实测状态交给冻结的世界模型，只调质量、摩擦或负载这类物理参数，让模型预测尽量贴近实测，再把估计值用于仿真校准或在线控制。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| DR | Domain Randomization | 训练时对动力学参数取不同值 |
| COM | Center of Mass | 质心，如躯干前后偏移 |
| IMU | Inertial Measurement Unit | 机载角速度和重力方向相关观测 |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 实验使用的无梯度优化基线 |
| OSI | Online System Identification | 实验中的监督回归基线 |

## 为什么重要

加负载后身体反应变了，不必一概把问题归咎于策略。用同一段反馈拟合模型输入，可以定位哪些参数可能变了；但不同参数可能产生近似的运动，拟合低误差也不代表找回了真值。

## 核心机制

```mermaid
flowchart LR
    A["随机化仿真数据"] --> B["训练动力学参数条件的世界模型"]
    B --> C["冻结模型，从实测时窗重放动作"]
    D["编码器与 IMU 观测"] --> C
    C --> E["用多步误差的梯度更新参数输入"]
    E --> F["从损失曲率估计不确定性"]
    F --> G["离线：择优移动 DR 区间并微调"]
    F --> H["在线：过滤参数后输入条件策略"]
```

世界模型从域随机化仿真轨迹学习一步状态转移，可复用基于模型的强化学习中训练过的模型，也可为无模型策略单独训练。辨识时冻结权重，以状态估计器补齐每个时窗的初始状态，再按日志中的动作滚动预测。损失只在可观测通道上计算，按名义仿真中每个通道的单步变化归一化，并减小大残差的权重。Adam 把多步误差反传到参数输入，Sigmoid 将候选值约束在训练时的 DR 区间内。此时每轮搜索只调用世界模型。

- **离线校准。** 完整 Laplace 近似用残差雅可比的 Gauss–Newton 曲率矩阵，保留参数间的耦合。作者在仿真中校准覆盖率，再以参数组覆盖率至少 75%、点估计偏离原范围中点至少两个标准差为条件，调整对应 DR 区间后在仿真中微调。边界处的估计可作为扩展区间的依据。
- **在线控制。** 策略训练时同时接收加噪参数与不确定度，不确定时把参数输入逐渐混回范围中点。MK1 部署时从最近 10 秒日志中选择有运动的短窗，从上次估计执行 8 步 Adam，以对角曲率近似测量方差并对每个参数做标量卡尔曼滤波。摩擦和左右手负载的估计与不确定度作为策略输入。曲率不足时跳过更新，拟合损失过大时把输入不确定度复位到最高。

### 如何分辨参数耦合与不确定性

归一化参数 z 的局部 Gauss–Newton 曲率 H 来自多窗观测残差雅可比。完整 Laplace 协方差为 (H/κ²+12I) 的逆；κ 是通过仿真校准的温度，12 是 [0,1] 均匀先验的方差倒数。不确定性的上限为 1/√12≈0.289，等于随机真值用区间中点估计的 RMS；饱和不是实际误差的上界。对角近似忽略参数耦合，可能虚假自信。独立 NumPy 例：令 κ=1、H 的对角均100、交叉项90，则完整边际标准差0.15875、对角近似0.09449；交叉项100时曲率秩亏，完整标准差0.20982。低损失不等于参数唯一。

附录D将九段动作的512留出 rollout 对半分，校准/评价各256；κ=5.97跨动作，80%区间围绕收缩后的后验均值实测覆盖71–76%，未达到理想80%；围绕点估计覆盖更低，不能直接当真实覆盖保证。论文179维实验中85个难辨识参数属于关节摩擦、armature、连杆质量；5s增至20s，难辨识组仍差于中点，动作激励并非唯一限制，模型偏差同样关键。

## 源码运行时序图

以下为[官方六参数浏览器演示](../../sources/repos/wmsysid-web-demo.md)的运行时序。论文完整实现仍待发布。

```mermaid
sequenceDiagram
    autonumber
    participant Page as index.html
    participant Main as js/main.js
    participant Sim as js/sim.js
    participant Policy as js/policy.js
    participant Workers as js/worker.js
    participant Model as js/wm.js
    Page->>Main: 加载模块并启动 main
    Main->>Sim: loadScene 加载 G1 和 MuJoCo WASM
    Main->>Policy: loadPolicy 读取行走策略
    Main->>Model: loadWorldModel 读取演示世界模型
    Main->>Workers: initPool 初始化模型副本
    loop 浏览器持续采样与拟合
        Main->>Policy: act 从仿真观测计算动作
        Main->>Sim: step 执行动作并累计状态和动作日志
        Main->>Workers: sendWindows 分发 8 步时窗
        Main->>Workers: gradStep 提交候选参数
        Workers->>Model: lossAndGrad 多步预测并求梯度
        Workers-->>Main: 返回分片损失和参数梯度
        Main->>Model: Identifier.apply 合并梯度后更新参数
    end
```

主线程每隔 8 次优化更新重新采样窗口。估计用于展示参数和生成预测轨迹，演示的行走策略读取的仍是仿真观测。

## 实验与评测

| 协议 | 作者报告 | 读法 |
| --- | --- | --- |
| MuJoCo Unitree G1 仿真 | 参数规模从 5 扩到 94；联合估计 65 维时，归一化误差 0.073 | 不是 94 维真机辨识成绩 |
| 六组机器人与仿真器组合，图 5 | 在 MuJoCo-Warp / PhysX 中评估 8–44 个参数，以参数 DR 区间宽度归一化误差 | Sim-CMA 用原仿真器做 CMA-ES，WM-CMA 换为同一世界模型，OSI / OSI-seq 分别以短窗 MLP 和较长窗 GRU 直接回归 |
| G1 扩维，图 6 | 5–94 维中，共享的 5 个参数达到 0.15 误差需 0.28–0.91 秒 GPU 时间；加关节阻尼后全量误差由 0.073 升至 0.159 | 同一阈值下 Sim-CMA 更慢，但用完整预算通常更准 |
| MK1 离线 DR 精炼，表 III | 使用 6 分钟单独辨识数据，完整 Laplace 后站立指令下迈步时间占比 24.9%→5.9%；前行腿部 RMS 指令力矩 31.3→22.4 N·m | 初始策略故意训练在偏移的质心范围内，之后微调策略 |
| MK1 搬箱在线辨识，表 IV | 同一条件策略用固定中点估计为 32.2%，用在线估计为 19.0%；不接收参数的基线为 34.6% | 是零速命令期间腿仍运动的时间占比，不是跌倒概率或成功率 |
| 在线计算 | 最近 10 秒数据；Jetson AGX Thor 三个 CPU 核每次平均 2.46 秒，并行于 50 Hz 控制；负载估计收敛约 1–3 分钟 | 不在 50 Hz 电机/策略循环里逐次完成辨识 |

## 与其他工作对比

与仿真器环内 CMA-ES 不同，WMsysID 把同一段动作喂给可微代理并回传参数梯度。与只让网络从历史输出隐变量的适应策略相比，它提供物理参数和相应不确定性，但也受模拟参数范围和世界模型误差制约。

## 结论

先问“这段动作能不能区分两个参数”，再决定要不要把辨识值送进控制器。

- 把辨识时延、估计收敛时间和控制频率分开读。
- 离线改随机化和在线改策略输入是不同实验。
- 预测误差低不代表每个参数都可辨识。

## 工程实践

用[关节系统辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)检查激励是否足够，再按 [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)分别留校准和评估记录。作者的浏览器示例让 MuJoCo G1 拟合 6 个参数，不是 94 参数训练栈，也不是真机重放。

### 浏览器实测（2027-01-02）

[官方自测](https://wenxichen2746.github.io/WMsysID/test.html)实际运行 7/7 PASS：两组手写梯度对比预生成 PyTorch 参考相对误差9.2e-8、2.9e-7；滚动末帧最大绝对误差1.1e-6、1.5e-6；设置后总质量38.0411kg与参考相同，初始观测和首次动作通过门限；0.5s与2s状态最大差1.9e-7和2.9e-7，4s后仍站立行走（高0.740m，实测前进0.56m/s、命令0.6m/s）。单次环境测得2.19ms每个控制步（4物理子步+策略），不代表设备或真机实时性能。

互动演示实际点击 Random robot 后，六个真实参数变化、录制重新从0.1s累计；当时显示至少需2s记录、初始平均归一化误差18.0%，未等待完整收敛，因此不声称复现作者的3%最终误差。六个滑块分别是摩擦、躯干附加质量、躯干前/左COM、左右手负载。建议对比固定/随机速度、5/10/20s窗、初始/当前预测及真实值，关注有激励时估计变化与低残差下的参数混淆。

## 局限与资源开放状态

179 参数分析中，测试动作下的关节摩擦、电机等效转动惯量和连杆质量估计劣于直接取 DR 中点。弱激励和参数耦合会让残差无法区分参数，世界模型预测偏差也会淹没微弱动力学信号。MK1 实验中的高摩擦地垫估计接近 DR 上限，前臂支撑搬箱时手部估计反映腕部有效负载，不能直接读作秤重结果。

截至 2027-01-02，作者公开了浏览器演示源码、G1 行走策略与六参数世界模型权重，以及演示自测数据和仿真对照轨迹。项目页的论文代码按钮仍标为 “coming soon”，未发现完整实验源码、MK1 真机日志或部署权重。[项目页归档](../../sources/sites/wmsysid.md) · [演示仓库归档](../../sources/repos/wmsysid-web-demo.md)

## 关联页面

- [系统辨识](../concepts/system-identification.md)：区分参数拟合、可辨识性及观测噪声。
- [关节系统辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)：设计能区分参数影响的激励。
- [ShadowMimic](paper-shadowmimic.md)：同样复用冻结世界模型做日志辨识，但拆分为 50 Hz 在线延迟补偿与离线等效执行器 R2S 重训，且不改动部署期 actor 输入。
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)：Stage 5 的真机适应。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：Stage 4 的日志校准与回训。

## 参考来源

- [论文原文、作者主页与代码状态](../../sources/papers/wmsysid-arxiv-2612-25700.md)
- [官方项目页及演示](../../sources/sites/wmsysid.md)
- [浏览器源码、数据和权重](../../sources/repos/wmsysid-web-demo.md)

## 继续阅读

- [原文 §III–V](https://arxiv.org/html/2612.25700v1) 对照辨识机制与两组 MK1 真机实验；[作者页演示](https://wenxichen2746.github.io/WMsysID/#demo) 只看参数拟合与运动激励的关系。
