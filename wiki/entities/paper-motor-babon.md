---
type: entity
project_id: babon-motor-musculoskeletal
title: "MOTOR：GPU 肌骨逆动力学与人体运动估计"
project: https://github.com/Babon-Innovations-b-v/motor
code: https://github.com/Babon-Innovations-b-v/motor
tags: [paper, musculoskeletal, inverse-dynamics, human-motion, simulation, gpu]
status: complete
updated: 2027-01-01
summary: "用 SOMA 多帧位姿与已知或估计的人体几何及地面，GPU 拟合肌骨模型并估计 GRF、关节力矩及肌肉激活；旧论文 416 肌肉，新版 XML 444 驱动元素，非单图直接测力。"
original:
  - ../../sources/papers/motor-babon-working-draft-2026-11-18.md
sources:
  - ../../sources/papers/motor-babon-working-draft-2026-11-18.md
  - ../../sources/repos/babon-motor.md
related:
  - ./project-breath.md
  - ./soma-x.md
  - ./paper-opencap-monocular.md
  - ./newton-physics.md
  - ../methods/inverse-dynamics-control.md
  - ../methods/robot-simulation-integration.md
---

# MOTOR：GPU 肌骨逆动力学与人体运动估计

## 一句话定义

MOTOR（Musculoskeletal Optimisation Through Open Robotics Simulation）将连续 SOMA 人体姿态拟合到受关节范围、耦合约束的 MyoFullBody，利用 Newton/MuJoCo Warp 逆动力学及静态优化估计关节角、接触力和肌肉力，而非测量静态照片中的真实肌力。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| RRA | Residual Reduction Algorithm | 修改有限轨迹/惯量降低动力学残差 |
| GRF | Ground Reaction Force | 地面反力 |
| COP | Center of Pressure | 接触压力中心 |
| EMG | Electromyography | 肌电 |
| ISB | International Society of Biomechanics | 生物力学关节坐标建议 |
| BW | Body Weight | 体重力，用于误差归一化 |

## 核心信息

| 项 | 核查 |
|---|---|
| 原文 | [2026-11-18 working draft](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/paper/motor/main.pdf)，24 页，非已确认同行评审 |
| 作者与机构 | J.P. Kardolus；Babon Innovations B.V.（荷兰乌得勒支） |
| 代码 | [MOTOR](https://github.com/Babon-Innovations-b-v/motor)，MIT，固定 bb9b7a1f（2026-12-22） |
| 数据 | [OpenCap LabValidation](https://simtk.org/opencap)，作者以实验室动捕、测力台及 EMG 对照，另见 [SCORE 验证代码](https://github.com/Babon-Innovations-b-v/score) |

## 为什么重要

一个人体可视化模型的关节姿态不等于物理合理的动作，多个不同激活组合可产生近似相同的外在轨迹；接触、质量、肌骨参数、动力学和实际测量决定估计是否可信。逆问题可产生可解释的拟合诊断，辅助动作数据评审、人机交互仿真检查，并不直接提供机器人的执行器控制律。

## 核心原理

1. **匹配与缩放：** SOMA 人体皮肤、自定义身高/质量、27-joint rig 的各段世界位姿和地面 triangles 输入。按骨段长度和质量缩放肌骨体；旧论文 102 个解剖标记中 84 用于拟合，最小化 bone-group rotation、marker location 和皮肤外骨深度三项损失。关节范围与耦合为硬约束。Level 1 离线 synthetic bodies 校准、Level 2 约 30 帧个体常数拟合、Level 3 固定常数逐帧 IK，6Hz 零相位滤波后求导。
2. **接触与 RRA：** 利用地面及足底视觉约束计算接触；3 轮 residual reduction，骨盆平移≤2cm、段旋转≤5°、质量变化≤2%。论文的接触阈值 5mm，视频识别站脚可容许距地 5cm；仅针对所测条件，不能保证所有接触成立。
3. **双阶段逆力学：** 先固定骨盆平衡方程求 GRF 的非负摩擦锥系数，再给定 GRF 解肌肉激活/关节止挡；激活范围 [0,1]，平方激活优化。定性的动力学关系是 tau_ID = J^T f + R F_muscle + tau_other + residual；R 由力臂/耦合决定。即使 tau_ID 已知，多个肌肉的冗余也使逆解非唯一。残差和 reserve 仅记录不施加；不是逐步 forward simulation 或实际肌肉神经驱动。
4. **模型版本：** 2026-11-18 论文使用旧 416 肌肉体。12/22 的公开 commercial body 删除非商业 MoBL-ARMS，换 Seth 肩臂、Holzbaur 肘肌与 Lee 手并做左右镜像。本次解析固定 XML 的 actuator 元素得躯干文件210、腿部80、每侧77，210+80+154=444；这是模型驱动元素数，不是现实人体肌肉数量，不表示每个肌肉的力都已直接验证。模型 peak isometric force 亦未按受试者强度缩放。

## 流程总览

```mermaid
flowchart LR
    J["多帧 SOMA job 与地面"] --> Z["缩放 MyoFullBody"]
    Z --> F["个体常数与逐帧 IK"]
    F --> R["滤波、接触、RRA"]
    R --> I["逆动力学"]
    I --> G["六维骨盆平衡求 GRF"]
    G --> A["固定 GRF 求肌肉 activation"]
    A --> O["力、角度、residual 与 reserve"]
    O --> T["可选 whole-trial solve"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as motor.run CLI
    participant B as sizing and myo
    participant F as fit
    participant R as contact and rra
    participant S as batched and muscles
    participant O as records and trial
    U->>B: job.json、targets.npz 与质量身高
    B->>B: commercial body 组装和缩放
    B-->>F: 模型及 SOMA frames
    F->>F: 个体常数、逐帧 pose
    F-->>R: 拟合路径
    R->>R: 接触和有限残差修正
    R-->>S: 过滤路径、地面接触
    S->>S: 逆动力学和两阶段静态优化
    S-->>O: activation、肌肉力及 residual
    opt job 指定 whole-trial
        O->>O: 求解运动和接触或肌肉
    end
    O-->>U: out.json 和 out.npz
```

对应 [motor/run](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/motor/run/__init__.py)；默认 CUDA 批处理，CPU 逐帧 fallback，工作路径需要时间序列而非一张图片。

## 实验与评测

| 作者指标 | 旧体 11/7–9，416 | 新 commercial 12/10，444 | OpenCap 对照 |
|---|---:|---:|---:|
| 45°非跳落 15 角 MAE | 5.6° | 6.11° | 4.8°，单目 |
| 两个±45°相机各自单目输入，双脚竖向 GRF 四活动等权 MAE（%BW） | 13.3 | 15.32 | 11.4，双目 |
| 15 个 joint moments（%BW×height） | 2.17 | 2.27 | 1.22，双目 |
| 肌电相关 mean r | 0.23 | 0.273 | — |
| L4 solver median（每录制） | 66.214s，715 runs | 94.3s，669 runs | 既有计时硬件未知 |

旧试验 716/720 输入 scored；新版 717/719（均 9 subjects）。新版 GEM-X 输入重估且拟合也改变，表格不是只换肌骨体的受控消融，亦不是同硬件端到端速度对比。

关键负面证据（旧论文附录）：159 trial 用实验室运动与测力台作为输入时，非 drop jump 的 joint moments 误差才降至 0.42–0.80% BW×height（新体未重跑）。旧体骨盆力残差 median 7.2% BW，超目标 2%；平均仅20.4%帧同时满足力/矩残余阈值，无 trial 全帧合格。EMG 相关很弱，不能保证个体肌肉的激活真实。

## 结论

**MOTOR 把物理 AI 的人体运动表示接到 GPU 肌骨逆动力学，适合规模化分析，但不等于测量实际个体的肌肉力。**

- 分开报告外观/运动拟合和动力学误差；同一轨迹的肌肉冗余需要明确力学/生理假设。
- 固定输入检查平衡 residual、关节 reserve、质量惯量、地面和单位；不要仅看渲染的颜色变化。
- 用测力台与动捕做输入替换对照，用 EMG 检查激活时间、相关性与跨主体泛化，保留负结果。
- 416 是论文时代的旧体，444 是新版组合 XML 计数；实验口径、源码依赖、许可要按版本核查。
- 求解时间不含 pose estimator，94 秒/recording 不是实时控制频率。

## 工程实践

公开 MIT 代码包含 run、fit、RRA、muscle 和 trial 模块及测试。采用 Python3.12；README 的历史 pins 与 12/22 pyproject 不一致，后者使用 Newton git 4430544f、MuJoCo 4.0.1、vendored MuJoCo Warp 4.0.1、Warp 1.19.0。新体各自保留 Apache-2.0、CC BY 4.0、BSD-3-Clause、MIT 等许可及署名，旧历史提交含非商用 MoBL-ARMS。先复核依赖和输入合同再上 GPU。本次独立检查 444 枚 XML actuator 并隔离运行官方纯 numpy/scipy 四组数学用例均通过；未执行完整 GPU 仿真、力估计算法实测或机器人真机。

## 与其他工作对比

OpenCap 的关节角对照用单目输入，地面反力与关节力矩用双目参考。MOTOR 对左右两个相机分别做单目推断。选型时应记录各项误差的观测配置，旧版与新版的差异还应考虑姿态估计输入和拟合设置的变化。

## 局限与风险

逆问题高度依赖外部运动/质量/接触观测；单张照片没有实际运动导数，不能反解当事人的真实肌力。GRF 双脚分配受接触/输入偏差影响，双脚力总量正确也可能单脚错误；高速落地、站脚遮挡及 30 Hz 视频重采样尤其敏感。论文工作草稿尚未确认同行评审，旧版关节与肌电误差高，非临床诊断或实体机器人安全工作依据。

## 关联页面

- [BREATH 可编辑数字人](./project-breath.md)；[SOMA-X](./soma-x.md)
- [OpenCap Monocular](./paper-opencap-monocular.md)；[Newton](./newton-physics.md)
- [逆动力学控制](../methods/inverse-dynamics-control.md)：估计逆动力学与闭环控制的边界。
- [机器人仿真集成](../methods/robot-simulation-integration.md)：肌骨模型、接触、求解、物理验证的独立组合。

## 参考来源

- [MOTOR 24 页原文归档（附录 A–E）](../../sources/papers/motor-babon-working-draft-2026-11-18.md)
- [MOTOR 源码、许可、新体 12/10 评测与测试归档](../../sources/repos/babon-motor.md)

## 推荐继续阅读

- [MOTOR 官方模型说明](https://github.com/Babon-Innovations-b-v/motor)
- [官方 12/10 商用体测评](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/paper/motor/evidence/commercial-labval-2026-12-10.txt)
