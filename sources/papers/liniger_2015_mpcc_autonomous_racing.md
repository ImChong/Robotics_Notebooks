# Optimization-Based Autonomous Racing of 1:43 Scale RC Cars（OCAM 2015 / MPCC）

> 论文来源归档（ingest）

- **标题：** Optimization-Based Autonomous Racing of 1:43 Scale RC Cars
- **缩写：** MPCC（Model Predictive Contouring Control）
- **类型：** paper / autonomous-car-racing / mpcc / trajectory-optimization / vehicle-dynamics
- **作者：** Alexander Liniger、Alexander Domahidi、Manfred Morari
- **机构：** 苏黎世联邦理工学院 Automatic Control Lab（ETH Zurich）
- **期刊：** *Optimal Control Applications and Methods (OCAM)*，Vol. 36, Issue 5, pp. 628–647，2015（arXiv:1711.07300v1）
- **arXiv：** <https://arxiv.org/abs/1711.07300>
- **PDF：** <https://arxiv.org/pdf/1711.07300v1>
- **代码：** <https://github.com/alexliniger/MPCC>（**已开源**，Apache-2.0；主入口 `C++/main.cpp` 与 `C++/MPC/mpc.cpp`）
- **核对范围：** 全文通读（§1–§8：自行车+Pacejka 模型、稳态速度解析揭示过弯/漂移平衡点、MPCC 轮廓与滞后误差公式、HRHC 分层对照与 DP 超车走廊、1:43 实车竞速）及官方仓 `README.md` / `C++/main.cpp` / `C++/MPC/mpc.cpp`
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 提出竞速控制奠基算法 **MPCC**——以弧长进展 \(\theta_A\) 将时间最优规划与轨道跟踪合并为 50 Hz 实时在线凸/非线性优化，并以稳态速度平衡流形严格区分正常转向、转向不足与不稳定过度转向漂移平衡点。

---

## 开源与复现核查（步骤 2.5）

- **仓库状态：** `alexliniger/MPCC` **已开源**（Apache-2.0），包含 C++ 实车/仿真框架、Python/MATLAB 版本。主程序 `C++/main.cpp` 通过 Eigen/JSON 读取 1:43 模型与赛道，每步调用 `MPC::runMPC`（基于 HPIPM / FORCES 类 QP 接口）。

## 核心摘录（来自论文全文）

### 1. 动力学建模与稳态速度平衡点揭示的“抓地 ↔ 漂移分叉”（§2–§3）

- 采用动态单车（Bicycle）模型：状态包含 \(x, y, \phi, v_x, v_y, r\)，轮胎力使用简化 **Pacejka Magic Formula**（峰值参数 \(B, C, D\)），同时在摩擦椭圆上叠加驱动力 \(F_{rx}\)。
- **稳态平衡点（Stationary Velocity Analysis）：** 通过求解恒定速度与曲率下的平衡方程，论文明确区分三类平衡分支：
  - **正常转弯 / 转向不足平衡：** 小侧偏角（\(|\alpha|, |\beta|\) 小），开环局部稳定，对应**不漂移抓地竞速**；
  - **不稳定过度转向（漂移）平衡：** 大后轮滑移与反打前轮舵角共存的鞍点流形，必须依靠闭环反馈稳定，对应**高侧滑漂移域**。

### 2. HRHC（分级动作库）vs MPCC（轮廓预测控制）（§4–§6）

- **HRHC（Hierarchical Receding Horizon Controller）：** 离线构建 **95 条** 稳态/过渡动作原语（trim library，其中包含 **26 个漂移动作原语**），在线以采样树搜索（时域 \(N=14\)）。实车单圈耗时 **9.5–9.8 s**，受离散原语精度与走廊贴合度限制。
- **MPCC（Model Predictive Contouring Control）：**
  - 引入虚拟弧长进度变量 \(\theta_A\) 与进给速率 \(v_\theta\)，在有限时域 \(N=40\) 内**同时最大化赛道前进距离与约束赛道边界**；
  - 将路径偏差正交分解为**轮廓误差 \(e_c\)（法向）**与**滞后误差 \(e_l\)（切向，用大权重压向零以使虚拟点贴合车位）**；
  - 在线线性化与 QP 求解（FORCES）以 **50 Hz**（\(T_s = 20\,\text{ms}\)）实时运行于 1:43 Kyosho dnano 实车（最高超 3 m/s，尺度折算约 465 km/h），圈速提升至 **8.9–9.2 s**。
- **双车对抗超车（§7）：** 外层动态规划（DP）在对手占据轨迹时生成可通行的局部避让上下界走廊，再交由 MPCC 实车完成干净超车。

## 对 wiki 的映射

- 概念页：[车辆轮胎动力学与摩擦圆](../../wiki/concepts/vehicle-tire-dynamics-friction-circle.md)、[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 0 & Stage 3
