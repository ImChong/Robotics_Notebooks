---
type: entity
tags: [repo, sim2real, isaac-lab, isaac-sim, actuator, system-identification, humanoid, unitree, dataset]
status: complete
updated: 2026-12-07
original:
  - ../../sources/repos/sage-sim2real-actuator-gap.md
related:
  - ../concepts/sim2real.md
  - ../concepts/system-identification.md
  - ../methods/actuator-network.md
  - ./isaac-gym-isaac-lab.md
  - ./amass.md
  - ./gr00t-visual-sim2real.md
  - ./nvidia-so101-sim2real-lab-workflow.md
  - ../queries/sim2real-gap-reduction.md
  - ./paper-pace-sim2real-legged-robots.md
  - ../queries/actuator-drive-chain-selection-loop.md
sources:
  - ../../sources/repos/sage-sim2real-actuator-gap.md
  - ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
summary: "SAGE 在 Isaac Sim 中重放关节轨迹并与真机日志对齐，用 RMSE/相关/余弦相似度等指标量化执行器层 sim2real gap，并支持导出成对数据用于 gap 补偿建模。"
---

# SAGE（Sim2Real Actuator Gap Estimator）

**SAGE** 是面向 **关节运动执行器层** 的 sim2real 度量工具链：同一组参考轨迹分别在 **Isaac Sim 仿真** 与 **真实机器人** 上执行，对齐日志格式后做 **统计对比与可视化**，并可进一步整理为 **成对时序数据** 供学习类 gap 补偿模型使用。

## 一句话定义

用可复现脚本把「仿真里关节实际跟上指令的程度」和「真机同一指令下的响应」拉到同一指标体系里量化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| SysID | System Identification | 系统辨识，估计物理/动力学参数 |
| AMASS | Archive of Motion Capture as Surface Shapes | 大规模统一人体动捕数据集 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |

## 为什么重要

- **执行器 gap** 常被 lump 进「动力学不准」，但工程上需要独立度量：PD 带宽、摩擦、温度与电流限制、通信抖动都会体现在关节状态轨迹上，而不是仅靠刚体参数随机化就能覆盖。
- **闭环前置**：在堆 DR 或训练 ActuatorNet 之前，先知道「差在哪几个关节、差在位置还是力矩通道」能显著减少盲调。
- **与 NVIDIA 栈对齐**：绑定公开 README 中的 **Isaac Sim 5.0 + Isaac Lab 2.2** 版本组合，便于与社区其他 Isaac 项目对照复现。

## 流程总览

下列主干对应仓库默认「重放 → 采集 → 分析」路径；OSMO 分支将仿真/分析作业外包到平台调度，数据契约不变。

```mermaid
flowchart LR
  subgraph in [输入]
    m[Motion files\n关节名 + 弧度轨迹]
    cfg[assets.py 与 valid_joints\nkp/kd/控制频率]
  end
  subgraph sim [仿真]
    isaac[Isaac Sim 重放\nrun_simulation.py]
    outS[output/sim/...\ncontrol + state_motor CSV]
  end
  subgraph real [真机]
    rob[run_real.py\n厂商分支]
    outR[output/real/...\n控制 + 状态 + 事件]
  end
  subgraph ana [分析]
    cmp[run_analysis.py\n对齐时间轴与关节子集]
    met[RMSE / MAPE /\n相关 / 余弦相似度]
    fig[关节级曲线与箱线图]
  end
  subgraph opt [可选下游]
    npz[成对 NPZ 等\ngap 补偿训练]
  end
  m --> isaac
  cfg --> isaac
  isaac --> outS
  m --> rob
  cfg --> rob
  rob --> outR
  outS --> cmp
  outR --> cmp
  cmp --> met
  cmp --> fig
  met --> npz
  fig --> npz
```

## 核心机制（知识归纳）

1. **同一运动文件驱动两端**：减少「任务不一致」带来的伪 gap；剩余差异主要来自仿真动力学、控制器实现与真机执行链。
2. **显式控制器对齐假设**：`kp`、`kd`、控制频率在 CLI 与 `assets.py` 中有优先级；若与真机采集时不一致，README 警告会 **放大** 表观 gap——这既是陷阱也是用 SAGE 反查配置错误的手段。
3. **日志语义对齐**：仿真与真机在 CSV 字段、时间戳单位、类型枚举上存在差异（README 对比表），分析脚本承担规范化与对齐。
4. **多机器人、多负载数据叙事**：README 描述 Unitree H1-2 上身 + 负载档与 RealMan 四臂结构，用于研究 **跨条件泛化** 或 **载荷引起 gap 变化**。

## 常见误区或局限
- **把 gap 全归因于仿真器**：未对齐控制频率与 PD 时，测到的是「接口不一致」而非物理差异。
- **忽略时间对齐**：真机不规则采样与仿真固定步长混用需要谨慎重采样或事件对齐，否则相关/余弦指标会失真。
- **跳过 valid_joints 语义**：只评「能动的子集」与评全身自由度，结论不可直接比较。

## 许可证与获取

- 开源仓库（GitHub 发布）；**许可证** 以仓库 LICENSE 为准。

## 与其他页面的关系

- 与 **[Sim2Real](../concepts/sim2real.md)**：SAGE 聚焦执行器与关节轨迹层；视觉、地形、感知 gap 不在默认管线内。
- 与 **[System Identification](../concepts/system-identification.md)** 与 **[Actuator Network](../methods/actuator-network.md)**：SAGE 提供数据与指标接口；SysID / 学习式执行器模型是下游消 gap 手段。
- 与 **[PACE](./paper-pace-sim2real-legged-robots.md)**：SAGE 偏 **gap 度量与成对数据**；PACE 偏 **参数辨识 + RL 训练闭环**（同为执行器层，栈与目标不同）。

## 推荐继续阅读

- 上游仓库 README：<https://github.com/isaac-sim2real/sage>
- Isaac Lab 安装文档：<https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html>
- [AMASS](./amass.md)（人体动捕元数据，常与重定向轨迹来源一起出现）

## 参考来源

- [sources/repos/sage-sim2real-actuator-gap.md](../../sources/repos/sage-sim2real-actuator-gap.md)
- [NVIDIA SO-101 Sim2Real 课程](../../sources/courses/nvidia_sim_to_real_so101_isaac.md) — Strategy 4：SAGE + GapONet 教学模块

## 源码运行时序图

入口命令：`${ISAACSIM_PATH}/python.sh scripts/run_simulation.py --robot-name h1_2 --motion-source amass --motion-files motion_files/h1_2/amass --valid-joints-file configs/h1_2_valid_joints.txt --output-folder output --fix-root --control-freq 50 --kp 100 --kd 2 --headless`，真机侧 `python scripts/run_real.py --robot-name {g1|h12|realman|so101} --motion-files ... --output-folder ...`，最后 `python scripts/run_analysis.py --robot-name h1_2 --motion-source amass --motion-names "*" --output-folder output`。

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户命令行
  participant RS as run_simulation.py
  participant JB as JointMotionBenchmark
  participant ISA as Isaac Sim World与Articulation
  participant RR as run_real.py
  participant COL as 厂商collector_main
  participant RA as run_analysis.py
  participant CMP as RobotDataComparator
  U->>RS: 传入robot-name motion-files kp kd control-freq
  RS->>JB: 启动SimulationApp后构造JointMotionBenchmark
  JB->>ISA: _setup_simulation 加载USD与地面 建立Articulation
  loop 每个motion文件
    RS->>JB: set_motion 读取首行关节名并按valid_joints过滤
    JB->>ISA: _config_controller 用set_gains写入kp与kd
    JB->>ISA: run_benchmark 先5秒线性插值到起始姿态
    loop 每个控制步
      JB->>ISA: set_joint_position_targets 后world.step
      JB->>JB: _log_state 追加output/sim下control.csv与state_motor.csv
    end
  end
  U->>RR: 同一motion文件上真机
  RR->>COL: 按robot-name分派unitree realman so101的collector_main
  COL-->>RR: 写出output/real下control state_motor与event.csv
  U->>RA: 指定output-folder与valid-joints-file
  RA->>CMP: visualize_all_comparisons与analyze_all_data
  CMP->>CMP: align_data 按MOTION_START对齐并线性重采样
  CMP-->>RA: calculate_metrics 输出RMSE MAPE相关与余弦的xlsx和曲线图
```

图依据：`isaac-sim2real/sage@5b31cfa`（2026-12-07 核对），通读了 `README.md` 运行步骤、`scripts/run_simulation.py`、`scripts/run_real.py`、`scripts/run_analysis.py`、`sage/simulation.py`（`JointMotionBenchmark`）、`sage/analysis.py`（`RobotDataComparator.align_data` / `calculate_metrics`）及 so101 / unitree collector 的入口与存盘函数；未安装 Isaac Sim、未连接真机、未实际运行（USD 资产为 Git LFS，克隆时未拉取），页内流程图中的「成对 NPZ」下游仅在 README 数据格式节有描述，`scripts/` 三个入口中未见对应生成步骤，故未入图。

## 工程实践

- **CLI 与配置优先级：** 命令行显式参数 (`--kp` / `--kd` / `--control-freq`) 优先于机器人 `assets.py` 默认配置，便于逐关节快速消融调参而不篡改仓库模板。
- **标准量化流水线：** 先在实机和 Isaac Sim (`scripts/run_simulation.py`) 同步重放 AMASS 类参考轨迹，再用 `scripts/run_analysis.py` 产出 RMSE、MAPE 与余弦相似度闭环定位失配关节。

## 关联页面

- [关节系统辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md) — 对照日志对齐指标与关节辨识所需的激励轨迹和验证数据。
- [NVIDIA SO-101 Sim2Real 实验 workflow](./nvidia-so101-sim2real-lab-workflow.md)
- [Sim2Real](../concepts/sim2real.md)
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [AMASS](./amass.md)
- [Sim2Real Gap 缩减实战指南](../queries/sim2real-gap-reduction.md)
- [执行器驱动链选型闭环知识链](../queries/actuator-drive-chain-selection-loop.md) — SAGE 用于③层定位执行器层 sim2real gap 占比
