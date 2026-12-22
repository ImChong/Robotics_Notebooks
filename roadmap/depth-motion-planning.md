# 运动规划与轨迹生成（Motion Planning）

**首屏导读**：

- **为谁**：已能算出机械臂的目标构型，想让它绕过障碍、按时到达并可靠停稳的人。
- **路径**：Stage 0–5 · 碰撞距离 → 搜索与采样 → 平滑与定时 → 动力学可行性 → 跟踪验收 → 障碍变化后重规划。
- **纵深路线**：从[主路线](motion-control.md)的数学与本体建模进入，向传统控制、接触操作和移动操作交付轨迹或停止原因。

## 按目标选读

<a id="study-guide"></a>

- **起步**　会用正运动学计算工具位置后，先读[碰撞距离](../wiki/concepts/collision-distance-optimization.md)。用一条端点安全但中段穿障的线段检查碰撞检测。
- **任务选读**　在 CPU 上做[窄门实验](#lab-n2)。Stage 1–3 查路径和定时，补 M04 后再核对实际净距与停稳（T3）。封路时即使有旧轨迹也不得继续交接。
- **研究复现**　从网格搜索读到[快速扩展随机树（RRT）](../wiki/methods/rrt.md)。固定场景、种子、搜索预算和跟踪器，给同一批可行路径删去转折后，时间缩短是否伴随更多净距不足？同时保留被拒绝的路径。
- **带回主线**　将基座系停稳位置、最小净距和禁止交接的原因送回 [M09](motion-control.md#module-m09)。

## 路线一览

```mermaid
flowchart LR
  S0["Stage 0 构型空间<br/>检查整条边"]
  S1["Stage 1 寻路<br/>A* 与 RRT"]
  S2["Stage 2 轨迹生成<br/>捷径与定时"]
  S3["Stage 3 可行性<br/>速度、加速度、力矩"]
  S4["Stage 4 闭环跟踪<br/>复核实际间距"]
  S5["Stage 5 场景变化<br/>重规划与停止"]
  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  S3 -. "超限则放慢" .-> S2
  S4 -. "余量不足则换路" .-> S1
  S5 -->|到达且停稳| Ready["交给接触操作"]
  S5 -->|无可行轨迹且可保持| Hold["原位保持并请求换站位"]
  S5 -->|保持也不安全| Unsafe["中止规划并请求保护接管"]
```

## 这条路径怎么用

先完成 [M01 坐标与数值计算](motion-control.md#module-m01)和 [M02 运动学与动力学](motion-control.md#module-m02)。能区分基座系与世界系、用正运动学算工具位置、检查关节顺序与单位即可开始。做到跟踪时补 [M04 反馈](motion-control.md#module-m04)。[导航](depth-navigation.md)提供地图和可通行区域，[传统控制](depth-classical-control.md)负责执行，本路线负责从当前构型到目标的运动参考及可行性证据。

<a id="lab-n2"></a>

### N2 共用实验 · 同一扇窄门，三种结果

在仓库根目录用 Python 3.10+ 运行[配套样例](../examples/roadmap/README.md)。只需 CPU 和标准库。

```bash
python3 examples/roadmap/planning.py --out runs/roadmap/n2
```

两根水平直线滑轨分别控制工具的 x、y 位置。先从 (0.10, 0.20) m 移到检查点 (0.25, 0.20) m 附近停稳，再去 (0.90, 0.20) m。场景只在检查点更新一次。先读 `handoff.json` 的决定，再用 `trajectory.csv` 逐帧解释。

| 场景 | 变化 | 验收结果 |
|---|---|---|
| `open` | 两个通道均可通行 | 下通道直达，`replanned=false`，`status=ready` |
| `reroute` | 新障碍封住下通道 | 原路失效，改走上通道，停稳后 `status=ready` |
| `blocked` | 两个通道都封住 | 在检查点结束轨迹，`status=hold`，`reason=no_path` |

**工程出口（C，T2＋T3）**　复跑三种场景，交一条通过的轨迹、一条拒绝执行的候选和一份重规划决定。**科研出口（D，T5 限仿真）**　按 Stage 5 做同预算对照和独立复测。[验收分级](motion-control.md#practice-evidence)中的 T4 需要独立设备证据。这里没有真机、接触力或在线避人测试。

## Stage 0 构型空间与连续边碰撞检查

### 前置知识

知道工具中心与关节变量的关系。这个 XY 滑台的构型就是两轴位移。换成转动关节串联臂时，同一个末端点可能对应不同肘位，需要把每根连杆、自碰撞和负载都纳入检测。

### 核心问题

两个端点都安全，为什么中间仍会撞？实验的关节行程分别为 [0, 1] m 和 [0, 0.8] m。障碍圆心的 x 都是 0.50 m，初始 y 分别为 0、0.40、0.80 m。障碍半径 145 mm，工具半径 40 mm。把两者相加，工具中心经过门正中时单侧只剩 15 mm 净距。

### 推荐读什么

- [Modern Robotics](../wiki/entities/modern-robotics-book.md) 第 10 章，理解构型、自由空间与路径。
- [碰撞距离优化](../wiki/concepts/collision-distance-optimization.md)，把净距写成显式约束。

### 推荐做什么

在 `clearance` 中，把各圆心投影到线段并把投影参数截到 [0, 1]。取最近距离并扣除 185 mm，零长边直接按点检测。向下通道中心加障碍后，分别测检查点、终点和两点连线。两点都合格，线段的最小净距为 −185 mm。实验要求整段净距至少 4 mm。

### 学完输出什么

提交端点安全却连线碰撞的反例，说明 4 mm 是本模型的教学余量。若工具尺寸、定位误差或刹停距离变化，需要重新分配余量。

## Stage 1 网格搜索与采样树

### 前置知识

能够拒绝越界或净距不足的整条边，理解路径代价及搜索预算。

### 核心问题

网格太粗会漏掉通道。采样太少也可能错过入口。如何区分“这次没找到”和“这个场景确实过不去”？

### 推荐读什么

- [A*](../wiki/methods/a-star.md) 用起点累计代价和剩余距离下界排列候选。
- [LaValle 的 RRT（1998）](../wiki/methods/rrt.md)与 [Kuffner、LaValle 的 RRT-Connect（2000）](../wiki/methods/rrt-connect.md)，比较单树探索和双树连接。工程实现可查 [OMPL](../wiki/entities/ompl.md)。

### 推荐做什么

固定下通道封闭的场景，比较 5 cm 八邻接网格上的 A* 和快速探索随机树（RRT）。A* 按欧氏距离计边长与启发值，实际起点到最近网格点也要验碰撞。RRT 每次最多延伸 8 cm，10% 的采样直接指向目标。分别限制为 500 次节点展开和 500 次抽样，两种计数的计算成本不同。

### 学完输出什么

读 `benchmark.json` 的 `runs`，保存 `seed`、`method` 和首次找到几何路径的 `first_solution_ms`。无解为 `null`，不能填零。只有本例全堵场景可用几何直接证明阻断，膨胀圆在 x = 0.50 m 处覆盖整个 y 行程。

## Stage 2 删除冗余转折，给每段分配时间

### 前置知识

有一组彼此可连接的路径点，知道几何路径还没有速度。

### 核心问题

让机械臂高速通过尖角会要求速度瞬间改变。如何同时缩短路程并保持速度和加速度连续？

### 推荐读什么

- [轨迹优化](../wiki/methods/trajectory-optimization.md)，了解同时调整路径和约束的思路。
- [Pham 与 Pham 的 TOPP-RA（2018）](../wiki/methods/time-optimal-path-parameterization.md)，理解固定路径上的可达速度。需要限制加加速度时再读 [Ruckig](../wiki/entities/ruckig.md)。

### 推荐做什么

`shortcut` 从当前点向后找能直达的最远路径点，重新验整条边。对保留的每段，在归一化时间 u ∈ [0, 1] 上用 `s(u) = 10u³ − 15u⁴ + 6u⁵` 插值。两端速度和加速度都为零，转角处允许停下。若某轴位移绝对值为 d，时长为 T，该轴的峰值速度为 `1.875d/T`，峰值加速度为 `(10/√3)d/T²`。按最慢轴选 T，向上取整到 20 ms 的整数倍。自动定时后再核对峰值。若浮点舍入让临界值略超上限，增加一拍并复核。主动压缩时长造成超限则拒绝执行。

### 学完输出什么

保留原路径与捷径路径的分段时间、转折点和终点速度。这种停走式定时便于检查，但没有求全局最短执行时间，也没有约束加加速度。

## Stage 3 速度、加速度和力矩可行性

### 前置知识

能由关节位移和时长计算导数，能区分参考量与执行量。

### 核心问题

不超加速度限制仍可能超电机力矩。每轴等效质量 2 kg，滑轮半径 0.02 m，忽略摩擦和重力分量，轴端力矩为 `τ = m a r`。0.06 N·m 的力矩上限只允许 1.5 m/s²，比标称加速度限制 1.8 m/s² 更严格。单轴速度上限为 0.35 m/s。

### 推荐读什么

- [运动学可行与动力学可行](../wiki/concepts/kinematic-vs-dynamic-feasibility.md)，把位置、速度、力矩约束分开。
- [MoveIt 2](../wiki/entities/moveit2.md)，了解规划场景和执行接口。

### 推荐做什么

在仓库根目录启动 Python，运行下列两种定时。第二行得到可采样参考，第三行应在发出第一帧前抛出 `ValueError: infeasible timing`。用 Stage 2 的公式指出违反了哪一项上限。

```python
from examples.roadmap import planning as p
slow = list(p.timed_path([p.WAIT, p.GOAL]))
fast = list(p.timed_path([p.WAIT, p.GOAL], scale=0.5))
```

### 学完输出什么

交一组“同路不同用时”的通过与拒绝记录。换成转动关节或竖直执行器后，要加入惯量耦合、重力和外载荷。若静态持载已超限，单靠放慢无效。

## Stage 4 机械臂跟踪与预接触交接

### 前置知识

掌握 [M04 反馈](motion-control.md#module-m04)，知道位置、速度误差如何转成校正量。

### 核心问题

规划器验证的是参考路径。实际工具能否在跟踪滞后和执行器限幅下保住净距？

### 推荐读什么

- [传统控制的受约束跟踪](depth-classical-control.md)，核对参考与执行的分工。
- [接触操作](depth-contact-manipulation.md)和[力控基础](../wiki/concepts/force-control-basics.md)，区分预接触与建立接触。

### 推荐做什么

`track` 使用位置和速度反馈，逐轴限制力矩、加速度和速度。先预演候选轨迹，再检查每两帧实际位置之间的线段。筛选 `trajectory.csv` 的 `scenario=reroute`，按 `t_s` 对齐参考 `x_ref_m,y_ref_m` 与执行 `x_m,y_m`。记录最小 `clearance_m`、最大 `peak_axis_torque_nm` 和位置误差 `error_m` 的均方根。速度上限按单轴判断，`speed_m_s` 是合速度。

### 学完输出什么

只有整段实际净距 ≥ 4 mm、末帧位置误差 ≤ 1 mm、末帧速度 ≤ 1 mm/s 且 `handoff.json` 中 `reroute.status` 为 `ready`，才将基座系末帧位置交给 [M09](motion-control.md#module-m09) 和 [D10 接触操作](depth-contact-manipulation.md)作预接触参考。复跑示例中该段最小净距约 9.97 mm。操作侧仍需验证工具坐标、负载补偿和接触力。

## Stage 5 障碍变化、重规划与失败返回

### 前置知识

能从轨迹里提取停止时的实测构型、速度与场景更新时间。

### 核心问题

原路失效后，改走另一条路还是留在原位？在线系统还要考虑计划出炉时观测是否已过期。

### 推荐读什么

- [移动操作](depth-loco-manipulation.md)，把机械臂规划失败交给上游站位决策。
- [足步规划](../wiki/concepts/footstep-planning.md)与 [GCS 人形足步规划](../wiki/entities/paper-humanoid-footstep-planning-gcs.md)。把“通道”改为可落脚区域时，还需枚举支撑脚与接触切换，交给 [M05](motion-control.md#module-m05) 检查可达性和稳定性。

### 推荐做什么

1. **动态回归**　对照 `handoff.json` 的 `update_s`，三条轨迹到该时刻必须一致。`trajectory.csv` 的 `clearance_m` 对应刚走完的线段。场景更新瞬间，用实际位置在新场景复算 `update_clearance_m`。例如 `blocked` 的最后一段净距约 135.15 mm，更新后检查点仅余 64.99 mm。
   - 从实际位置和残余速度预演 1 s 原位保持。核查 `hold_min_clearance_m` 和 `can_hold`。预演沿用 Stage 4 的净距、行程和停稳要求，不计入已执行轨迹。若保持也不安全，返回 `status=unsafe`、`reason=checkpoint_unsafe`，中止规划并请求保护接管。可把检查点 x 改为 0.32 m 复现这个反例。
   - 通过保持检查后再验证原路。若两条通道都被堵住，禁止继续发原来的参考。保留 `blocked.final_xy_m`、`reason` 和 `status=hold` 给 [D16 移动操作](depth-loco-manipulation.md)请求换站位。停稳后重新观测，再决定是否重试。
2. **科研对照**　读 `benchmark.json` 的配对记录。相同 RRT 路径分别直接定时和先删转折再定时。首次解时间只算寻路，两组复用同一数值。另报执行时长、跟踪误差和净距。未找到路径的比例按全部尝试计，`rejected_given_path` 仅在找到路径的候选中计算。耗时随机器变化。
3. **找一个反例**　固定种子 0–9，此场景复跑中两组均找到 10 条路径。原路径跟踪拒绝 3/10，捷径组拒绝 1/10。然而种子 5 的捷径将用时从 9.46 s 缩到 6.52 s，实际最小净距从约 4.68 mm 降到 3.89 mm，未达到 4 mm 要求。此时应拒绝该候选，重新验原路径或换路。

### 学完输出什么

**T3**　交三份输出和一次失败复盘。仿真只在预设的停稳点更新障碍，计算期间保持场景冻结，未验证运动中紧急制动、连续障碍预测或实机响应时限。

**T5（限仿真）**　检验“捷径能否在相同净距要求下减少可执行轨迹的时长”。预先冻结阈值与总计算预算，在独立的门宽、起点和障碍布局上分层复跑。统计全体成功率，再对两组都能执行的路径比较用时，单列单侧失败。按布局配对报告不确定区间，不能将同一布局的逐帧记录当作独立样本。评价细节见[具身测评](depth-embodied-eval.md#lab-d27)。
