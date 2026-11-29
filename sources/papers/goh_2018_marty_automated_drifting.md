# A Controller for Automated Drifting Along Complex Trajectories（AVEC 2018 / Stanford MARTY）

> 论文来源归档（ingest）

- **标题：** A Controller for Automated Drifting Along Complex Trajectories
- **缩写：** MARTY Drift Controller（Stanford DDL）
- **类型：** paper / autonomous-drifting / vehicle-dynamics / nonlinear-control / stanford
- **作者：** Jonathan Y. M. Goh、Tushar Goel、J. Christian Gerdes
- **机构：** 斯坦福大学 Dynamic Design Lab（Stanford DDL）
- **会议：** *14th International Symposium on Advanced Vehicle Control (AVEC 2018)*（2018）
- **原文 PDF：** <https://ddl.stanford.edu/sites/g/files/sbiybj25076/files/media/file/2018_avec_goh_controller.pdf>
- **代码：** **未开源完整实车控制器代码**；算法方程、轮胎参数与控制增益在论文 §2–§4 完整公开。
- **核对范围：** 全文通读（§1–§5：动力学模型与 Fiala 轮胎、速度方向旋转角率与合成横摆率解耦律、后轮摩擦圆推力角映射及全尺寸 DMC DeLorean 实车漂移测试）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 斯坦福 DDL 在全尺寸电动 DeLorean（MARTY）上提出**路径跟踪与大侧偏角漂移稳定物理严格解耦**的非线性控制器，将大反打前轮与饱和后轮摩擦圆推力角精确协同，在弯率变化的复杂赛道上以高达 `-40°` 侧滑角取得 `0.18 m` 横向跟踪 RMS 精度。

---

## 核心摘录（来自论文全文）

### 1. 解耦难题：如何边稳定“不稳定漂移平衡态”边精准走弯道？

在常规抓地驾驶中，前轮主要负责指向轨迹、小侧偏角天然稳定；进入高速漂移状态（侧偏角 \(|\beta| \approx 30^\circ\text{–}40^\circ\)）后，后轮纵向牵引力会强烈挤占侧向抓地力（摩擦圆耦合），车头反打指向与真实速度矢方向大幅偏离，开环极易原地打转（spin-out）。

### 2. 速度矢量旋转角率（\(\dot{\phi}\)）与合成横摆率（\(r_{\text{syn}}\)）精确解耦（§3）

- **路径跟踪外环（控制速度矢量旋转，不直接控车身朝向）：** 利用运动学恒等式 \(\dot{\phi} = \dot{\beta} + r\)（速度矢量方位角变化率等于侧偏角速度加横摆角速度），令路径误差调节期望速度旋转率 \(\dot{\phi}_{\text{des}}\)，进而通过前轮期望侧向力由 Fiala 轮胎反演得出**前轮转向角指令 \(\delta\)**。
- **姿态—滑移稳定内环：**
  1. 给定目标稳态/过渡漂移侧偏角 \(\beta_{\text{des}}\)（可随弯道曲率切换正负左右甩尾），构造**合成横摆率（synthetic yaw rate）** \(r_{\text{syn}}\) 来消除 \(\beta - \beta_{\text{des}}\) 误差同时保证 \(\beta_{\text{des}}\) 平滑追踪；
  2. 利用后轮饱和摩擦圆的矢量关系，直接由所需的后轮纵向推力与侧向力比率构造**推力矢量方向角（thrust angle）** \(\gamma = \arctan(F_{yr}/F_{xr})\)，在线反算出后轮滑移率并映射到后轮期望轮速指令 \(\omega_{\text{des}}\)（油门驱动执行）。

### 3. 全尺寸电动 DeLorean 实车验证（§4）

- **平台与传感器：** 全尺寸改装后驱电动跑车 **MARTY**（~1700 kg 级 DeLorean DMC），250 Hz RTK-GPS + IMU 状态融合。
- **测试赛道与指标：** 含连续 S 弯与变曲率弯道（曲率范围 \(1/7 \text{–} 1/20\,\text{m}^{-1}\)），车速 25–45 km/h、侧偏角达 **`-40 deg`**：
  - 全程横向路径跟踪 **RMS 误差 = `0.18 m`**；
  - 车身侧偏角稳定 **RMS 误差 = `2.4 deg`**；
  - 前轮转向与后轮轮速在连续左右换向甩尾切换时平滑且不失稳。

## 对 wiki 的映射

- 概念页：[车辆轮胎动力学与摩擦圆](../../wiki/concepts/vehicle-tire-dynamics-friction-circle.md)、[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4
