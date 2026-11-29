# Nonlinear Model Predictive Control for Automated Drifting（arXiv:2405.10859 / BMW + TU Delft）

> 论文来源归档（ingest）

- **标题：** Nonlinear Model Predictive Control for Automated Drifting
- **缩写：** Equilibrium-Indexed NMPC Drifting
- **类型：** paper / autonomous-drifting / nmpc / acados / bmw / tudelft
- **作者：** Koen Meijer、Tobias Albin、Laura Ferranti
- **机构：** BMW Group（慕尼黑研发团队）、代尔夫特理工大学（TU Delft）
- **arXiv：** <https://arxiv.org/abs/2405.10859>（2024）
- **PDF：** <https://arxiv.org/pdf/2405.10859v1>
- **代码：** **未开源**（基于量产 BMW M3 Competition 实车专有接口开发；求解架构采用开源工具 ACADO C++ 代码生成）。
- **核对范围：** 全文通读（§I–§V：三段式非线性控制器设计、简化前轮+完整 Magic Formula 5.2 后轮动力学、离线平衡流形查表+50 Hz ACADO SQP、量产 BMW M3 干/湿滑圆环半自动实测及 EPS 转向力矩瓶颈分析）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** BMW Group 与 TU Delft 在量产 **BMW M3 Competition** 上提出“离线漂移平衡流形查表 + 动态曲率基准转化 + 50 Hz ACADO NMPC”三段式漂移控制器，并在干/湿路面上首次定量揭示量产 ADAS 电动助力转向（EPS）30 Nm 扭矩上限对全自动大侧偏角漂移的物理制约。

---

## 核心摘录（来自论文全文）

### 1. 三段式协同架构（§II–§III）

1. **离线漂移平衡流形映射（Equilibrium Maps）：** 基于带载荷转移的非线性单车动力学（前轮用简化横向拟合，**后轮采用完整 Magic Formula 5.2 联合滑移轮胎模型**），预先求解不同轨迹半径与速度下的定常漂移平衡状态 \(\mathbf{x}_{\text{eq}} = [V, \beta, r, \omega_F, \omega_R, \delta, T_i]\)；
2. **动态曲率参考变换（Dynamic Curvature Referencing）：** 在线将当前相对参考圆弧的横向偏移与航向偏差 \((s_x, e_y, \Delta\psi)\) 转换为随误差修正的有效曲率目标，从而实时索引合适的漂移平衡目标；
3. **实时 NMPC 追踪（ACADO C++ SQP）：** 预测时域 \(N = 25\) 步，在 **50 Hz**（20 ms 步长）下使用 ACADO 生成的 SQP 求解器联合控制前轮转角 \(\delta\) 与后轴驱动力矩 \(T_i\)，显式约束转向速率、轮胎物理边界与侧偏角包络。

### 2. 工业界实车瓶颈揭秘：量产车 EPS 电机反打力矩极限（§IV）

- **实验平台：** 标准量产 **BMW M3 Competition** 乘用车，在干/湿高光滑试验场（skidpad）围绕 **`30 deg` 大侧偏角** 连续漂移测试。
- **关键实测发现：** 在高车速、大侧偏角下，前轮主销后倾与轮胎自回正力矩（self-aligning torque）随抓地力和反打速需求急剧升高；标准乘用车配置的 ADAS **EPS（电动助力转向）电机最大执行力矩仅约 ~30 Nm**，不足以在高速反打切换瞬间独自克服前轮回正力矩。因此团队采用了**半自动验证（由计算机控制全部后轮驱动力矩、辅助提示或人类协同突破 EPS 力矩瓶颈）**成功稳定维持 30° 干/湿滑漂移。这一发现直击实车工业落地的关键盲区——“传感器和算法算出来了，量产转向电机扭力不够快”。

## 对 wiki 的映射

- 概念页：[车辆轮胎动力学与摩擦圆](../../wiki/concepts/vehicle-tire-dynamics-friction-circle.md)、[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4
