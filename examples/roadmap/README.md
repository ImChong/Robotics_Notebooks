# 用一次观测延迟串起三个机器人项目

**先看一个看似成功的回合。** 机器人走到了桌边，最后的质心误差只有约 0.1 mm，但它在途中读到了旧观测，16% 的控制周期触发限幅。只验终点就会漏掉这次失败。

以下练习使用 Python 3.10 或更高版本的标准库，只需 CPU。在仓库根目录运行。默认写入 `runs/roadmap/`，重复运行会更新同名文件，保留对照组可另加 `--out 路径`。

```bash
python3 examples/roadmap/run.py
python3 examples/roadmap/run.py --replay runs/roadmap/failure.json
```

第二条命令只读取失败清单，使用其中的种子和参数重新积分，核对失败原因、时刻、误差与控制限幅，再运行一次修复版。可复制 `failure.json` 到另一份同版本代码中单独运行。修改判据或结果后，核对失败会返回非零退出码。

| 文件 | 第一次读时要回答的问题 |
|---|---|
| `summary.json` | `model`、`policies` 和 `budget` 固定了什么？`pilot_runs` 与 `runs` 是否分开？`comparisons` 中哪些回合提前中止？ |
| `steps.csv` | 按 `seed, controller, condition` 分组，首次出现旧数据的时刻、首次限幅和最终判定相隔多久？ |
| `failure.json` | 不依赖训练集或整批日志，能否还原第一个未通过的延迟回合？ |
| `replay.csv`、`replay.json` | 修复后观测年龄和质心误差是否恢复？ |
| `tasks.json` | 抓取命令发出后，物体是否真的被提起、释放并放进目标区？ |

<a id="shared-labs"></a>

## 三条可独立运行的纵深实验

每条命令都从自己的输入开始，使用 Python 3.10+ 标准库，无需先运行 `run.py`。下面的子目录彼此独立，重复运行会覆盖本实验的同名结果。可用 `--out` 保留另一组对照。

```bash
python3 examples/roadmap/estimation.py --out runs/roadmap/n1
python3 examples/roadmap/planning.py --out runs/roadmap/n2
python3 examples/roadmap/realtime.py --out runs/roadmap/n3
```

| 入口 | 第一处检查 | 用同一份输出继续 |
|---|---|---|
| [N1 估计与融合](../../roadmap/depth-state-estimation.md#lab-n1) | 在 `n1/metrics.csv` 选同一测试种子和滑移工况，固定控制器后改变估计器 | [反馈控制](../../roadmap/depth-classical-control.md#lab-d05)与 [PPO](../../roadmap/depth-rl-locomotion.md#lab-d15) 分别核对中止与限幅 |
| [N2 规划与轨迹](../../roadmap/depth-motion-planning.md#lab-n2) | 比较 `n2/handoff.json` 的 `reroute` 与 `blocked`，按场景查看 `trajectory.csv` | [接触操作](../../roadmap/depth-contact-manipulation.md#lab-d10)取候选位置，[移动操作](../../roadmap/depth-loco-manipulation.md#lab-d16)处理无路可走 |
| [N3 实时系统](../../roadmap/depth-realtime-systems.md#lab-n3) | 查 `n3/timing.csv` 的异步第 6 拍，对照响应时间、观测年龄和执行标记 | 用 `events.csv` 的 [teleop](../../roadmap/depth-teleoperation.md#lab-d02) 和 [rollback](../../roadmap/depth-sim2real.md#lab-d23) 各复盘一次接管 |

三组均为 T3 教学仿真。N1 在平面模型中模拟接触约束失效，N2 在停稳点更新二维障碍，N3 采用虚拟时钟。保留这些假设，避免将软件结果外推到整机。准备把示范用于训练时，另按[具身数据练习](../../roadmap/depth-embodied-data.md#lab-d34)检查扩增前后的来源分组。

<a id="elective-labs"></a>

## 双机会车与三个跨路线实验

在仓库根目录任选一条命令运行，均使用 Python 3.10+ 标准库。默认结果存入 `runs/roadmap/` 下各自的子目录。要保留原始结果，用 `--out` 指定另一个目录。

```bash
python3 examples/roadmap/conflicts.py
python3 examples/roadmap/conflicts.py --ticks 3 --out runs/roadmap/d13-short
python3 examples/roadmap/calibration.py
python3 examples/roadmap/slip.py
python3 examples/roadmap/identify.py
```

| 先做哪一项 | 打开记录 | 可复核的失败 |
|---|---|---|
| [D13 双机会车](../../roadmap/depth-multi-robot-collaboration.md#lab-d13) | 对照 `d13/results.json` 和 `d13-short/results.json` 的 `joint` | 缩到三拍后 7/8 台次到达，只有 3/4 队次完成。查哪次是超时，哪种策略会死锁 |
| [N4 相机标定](../../roadmap/depth-contact-manipulation.md#lab-n4) | `n4/points.csv` 与 `n4/summary.json`，按 `case` 对齐 | 把同一份位姿误差带到[台阶边缘](../../roadmap/depth-perceptive-locomotion.md#lab-d28)，找出高差合格但位置超限的一组 |
| [N5 指腹止滑](../../roadmap/depth-contact-manipulation.md#lab-n5) | `n5/feedback.csv` 与 `n5/summary.json`，按场景和反馈方式对齐 | 比较相机遮挡和触觉丢失，检查过载时报警后继续滑移的拍数 |
| [N6 转轴辨识](../../roadmap/depth-robot-modeling-digital-twin.md#lab-n6) | `n6/replay.csv` 与 `n6/summary.json`，按 `split` 分组 | 留出整条轨迹，比较两个模型的速度误差，检查换负载后结论是否仍成立 |

N4 为 T2 合成点几何核对。D13、N5、N6 是 T3 教学仿真，分别限制在离散图、单个指腹和单个转轴。所有数值用于核对样例，实机需重新标定并验证保护条件。

## 项目一　站住、迈步、停稳

从[状态估计 M03](../../roadmap/motion-control.md#module-m03)接到[传统运控 M05](../../roadmap/motion-control.md#module-m05)。[模型与控制器](walk.py)采用矢状面线性倒立摆，固定质心高度 0.80 m，地面水平，步长单位为米。左右脚在侧视图上可重叠。

- 每 20 ms 采样一次，运行 5 s。质心参考从 0.70 s 开始，用 2.40 s 从 0 平滑移动至 0.24 m。右脚、左脚、右脚依次摆动，时间窗为 0.80–1.40、1.64–2.16、2.40–3.00 s，落点分别为 0.12、0.24、0.24 m。离地与触地端点计为接触。按[摆动足练习](../../roadmap/depth-classical-control.md#lab-d05)复算第一个落脚点。
- `support` 给出支撑脚，`L`、`R`、`LR` 分别指左、右、双支撑。足底前后各 0.08 m。将请求的零力矩点 `cmd_zmp_m` 投影到支撑区间得到 `zmp_m`，在一个周期内保持不变，精确积分 `x'' = (9.81/0.80) (x − zmp)`。终止帧没有下一拍动作，相关列留空。
- 区分三个量。连续接触期间脚的水平位移记作 `slip_m`，投影后越界距离记作 `residual_m`，控制器请求被修正的距离记作 `projection_m`。前两者在这里由运动学与投影约束保证，第三个量揭示限幅程度。这个模型没有摩擦滑移、碰撞力、关节力矩或真实触地检测。
- 给带噪的质心位置和速度打上 `sensor_s`，估计器直接保持该采样值。参考与估计进入控制器，`x_m` 与 `vx_m_s` 真值只用于仿真、评分和训练奖励。1.88 s 时按种子施加一次速度扰动，训练和测试均不向策略透露扰动值。

## 项目二　同条件比较三种控制器

三组共用相同的参考、初态、测量及噪声、扰动、采样周期、支撑区与终止条件。控制器都在参考 ZMP 上加一个位置和速度误差的线性反馈量。查看[训练代码](walk.py)与[配对统计](run.py)。

| 组别 | 参数来源 |
|---|---|
| `feedback` | 解析反馈。忽略采样与限幅时，误差满足 `e'' + 8e' + 16e = 0`。 |
| `bc` | 用 4 条反馈示范做岭回归，输入为估计误差，标签为实际执行的 ZMP 减参考 ZMP。 |
| `ppo` | 从 BC 参数开始做 8 批 PPO-Clip 更新，每批 4 回合、4 轮全批梯度。高斯探索标准差 0.006 m，重要性比率用投影前的采样动作，裁剪区间 0.8–1.2。用归一化的折扣回报估计优势，折扣 0.98。评价时使用均值动作。 |

PPO 奖励惩罚位置、速度误差以及过大的投影修正。固定权重后才做比较。这里只有两个反馈参数和给定的摆脚轨迹。[M06 的数据隔离](../../roadmap/motion-control.md#module-m06)、[M07 的关节级步态与参考动作](../../roadmap/motion-control.md#module-m07)和 [D15 的独立训练协议](../../roadmap/depth-rl-locomotion.md#lab-d15)还有单独要求。

### 冻结判据与复跑

1. **先校准。** 训练用种子 0–3，校准用 4–6。校准时正常回合的质心均方根误差约为 1.7–3.3 mm，延迟后超过 30 mm。据此将教学误差界限定为 10 mm。终点误差不超过 10 mm，终点速度绝对值不超过 0.02 m/s，限幅比例不超过 5%。支撑位移与投影后残差的数值容差为 1e−9 m。以上仅适用于本例。
2. **再测试。** 留出种子 10–14。每个种子和控制器跑正常、延迟、修复三次，共 45 个评测回合。质心超出支撑区间 0.08 m 以上时提前中止，记为 `fall_proxy`，仅代表本模型失稳。跑完全程的 `finished` 仍须核对 `passed` 和 `failures`。
3. **逐拍定位。** 取种子 10 的 `feedback`。正常时 `t_s − sensor_s` 为零。在 `delayed` 中，1.00 s 至 2.50 s（不含终点）误读前 8 拍的缓存。首个旧观测出现在 1.00 s。即使最终停稳，5.00 s 判定时仍因跟踪误差和限幅比例失败。修复组 `repaired` 恢复正确的采样索引，其他条件不变。这里模拟的是缓存选错，不能用选取尚未到达的样本解决真实通信延迟。
4. **带回 [M08](../../roadmap/motion-control.md#module-m08)。** 本机复跑该例得到质心 RMSE 约 31.04 mm，修复后约 0.82 mm。按 [D23](../../roadmap/depth-sim2real.md#lab-d23)交 T3 记录，保留首次异常和最终判定两个时间。处理器、硬件在环、人工接管与整机均未实测。

初次试跑，三组正常与修复各通过 5/5，延迟各通过 0/5。延迟时反馈、BC、PPO 分别提前中止 1、1、2 次。单回合误差覆盖实际存活段，汇总均值只含完整回合，需与中止数一起看。`recovery_s` 是扰动后首次连续 0.20 s 满足位置误差 ≤ 10 mm 且速度误差 ≤ 0.02 m/s 的窗口起点相对扰动的秒数。未恢复时为空。

[配对报告 D27](../../roadmap/depth-embodied-eval.md#lab-d27)以 5 个初态为单位，按种子对齐通过率差，枚举 5⁵ 种有放回抽样取 95% 百分位区间。当前差值区间恰为 [0, 0]，只说明这 5 对通过标记相同。多个时间步、三个工况和同一次训练的策略均不能充作独立训练重复。

## 项目三　按指令取物，再查物体去了哪里

[桌边场景](manipulation.py)把行走的质心横坐标作为基座位置，桌边站位为 0.24 ± 0.03 m。先在固定基座验证红、蓝两条指令，再从起点执行同一站位目标。移动任务沿用种子 10、`feedback`、`nominal` 的整段轨迹，按 `base` 字段可在 `steps.csv` 中复查。最后 0.10 s 位置极差超过 3 mm 或未到桌边时禁止抓取。

读取 `events`，先确认目标 ID 与颜色，再跟踪抓取、移动、释放和独立核验。只有目标物体确实被提起、夹爪已打开且物体落在目标区才通过。每种颜色分别跑正常、首次漏抓、首次放偏和持续漏抓。前两种可恢复故障须重新观测后重试一次，持续漏抓须耗尽一次重试并停机请求接管。10 个用例是确定性回归，不能据此估计实际成功率。

这里使用固定中文模板、理想位置观测和二维几何夹爪，只检验端到端接口与失败恢复。按 [M09](../../roadmap/motion-control.md#module-m09) 至 [M12](../../roadmap/motion-control.md#module-m12) 补充相机标定、真实接触建模、条件策略及预测重规划对照，再申请完整结业。
