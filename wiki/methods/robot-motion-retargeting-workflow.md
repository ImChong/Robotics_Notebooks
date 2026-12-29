---
type: method
tags: [robotics, motion, retargeting]
status: complete
updated: 2026-12-29
summary: "将人体或其他机器人参考动作映射到目标机器人，并检查运动可行性。"
sources:
  - ../../sources/blogs/wechat_realxiaoze_robot_simulation_stack_2026-09-20.md
  - ../../sources/repos/platform-method-robot-motion-retargeting-workflow.md
original:
  - ../../sources/repos/platform-method-robot-motion-retargeting-workflow.md
related:
  - ../entities/paper-yanling.md
  - ../concepts/motion-retargeting-pipeline.md
  - motion-retargeting-gmr.md
  - robot-model-description-workflow.md
---

# Robot Motion Retargeting Workflow · 机器人动作重定向流程

## 一句话定义

将人体或其他机器人参考动作映射到目标机器人，并检查运动可行性。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| IK | Inverse Kinematics | 反求满足目标位姿的机器构形 |
| DoF | Degree of Freedom | 机器人可独立运动的维度 |
| SMPL-X | Skinned Multi-Person Linear Model with Expressive Hands and Face | 本文示例的人体参数化输入 |

## 为什么重要

不同本体的骨长、自由度、零位和限位不相同，直接复制人体关节角不能保证机器人运动可行。

## 主要技术路线（核心机制）

以 GMR 为例，先按人体与机器人配对配置加载 MuJoCo 模型和 Mink 帧任务；对人体关节位置缩放并加入偏移，再逐帧更新目标、解逆运动学并积分。默认包含构形限制，速度限制是可选配置。

```mermaid
flowchart LR
    N0["读取人体动作与帧率"]
    N1["校准坐标和骨架尺度"]
    N2["配置目标关节和任务权重"]
    N3["逐帧求解"]
    N4["回放并筛除不合格轨迹"]
    N0 --> N1 --> N2 --> N3 --> N4
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as smplx_to_robot.py
    participant Loader as SMPL-X loader
    participant Solver as GeneralMotionRetargeting
    participant Viewer as RobotMotionViewer
    CLI->>Loader: load_smplx_file 并对齐帧率
    Loader-->>CLI: 帧数据和人体身高
    CLI->>Solver: 初始化目标模型与 IK 配置
    loop 已载入的动作帧
        CLI->>Solver: retarget 输入人体位姿
        Solver-->>CLI: 机器人 qpos
        CLI->>Viewer: step 显示姿态
    end
    opt 指定输出路径
        CLI->>CLI: 保存根位姿和关节序列
    end
```

## 工程实践

先用站立、单侧抬手检查轴向和左右；记录源帧率、根位姿、四元数顺序及机器人关节名称。批处理后检查末端误差、关节限位与速度突变；步态还要核对足底滑移、触地时序。可作为跟踪训练的参考，不直接下发真机。

## 局限与风险

运动学适配不是动力学可行性证明；接触力、力矩饱和、冲击和稳定性需要独立验证。镜像、坐标约定和输出四元数顺序错配可能被单帧回放掩盖。

## 关联页面

- [PhyRes](../entities/paper-phyres.md) — 固定控制器，物理闭环预补偿参考命令以抵消重力下垂。

- [HMR-GPT：单目人体运动的智能体精修](../entities/paper-hmr-gpt.md) — HMR-GPT 用多模态 Agent 从单目视频中判断初始人体运动估计出错的部位及时间段，通过几何候选、留出帧验证和局部回滚改善世界轨迹及姿态。

- [KIT](../entities/paper-kit-keep-in-touch.md)：用物体相对接触记录跨人体重建、重定向和残差训练，并以接触几何/负荷与交付联合验收。

- [Persim Labs Human2Sim](../entities/persim-labs-human2sim.md)：人类视频重建与重定向之后，在仿真中模仿、强化学习，再用真机观测校准。

- [MimicPhys](../entities/paper-mimicphys.md)：固定同一跟踪器，利用短窗可微执行误差修正生成端参考，并区分生成误差和实际执行误差。
- [DexRetargetBench：灵巧手物交互重定向评测](../entities/dexretargetbench.md)：固定人手示范、目标机器人和仿真条件，检验控制器能否闭环复现示范物体的运动，而不只比较手部姿态。

- [动作重定向流水线](../concepts/motion-retargeting-pipeline.md)
- [GMR 动作重定向](motion-retargeting-gmr.md)
- [机器人模型描述](robot-model-description-workflow.md)

## 参考来源

- [GMR · SMPL-X 示例入口与求解器实现](../../sources/repos/platform-method-robot-motion-retargeting-workflow.md)

## 推荐继续阅读

- [官方离线入口](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/scripts/smplx_to_robot.py)
- [官方求解器](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/general_motion_retargeting/motion_retarget.py)

## 接触感知重定向实现

- [EMR](../entities/paper-emr-motion-retargeting.md)：离线预计算几何代理，在 CPU 上统一处理行走、灵巧手与全身物体交互。

### 近期工作（2026-12-16）

- [用接触压力重定向 VR 示范](../entities/paper-impress-pressure-retargeting.md)

- [YanLing](../entities/paper-yanling.md)：以移动表面局部锚点与接触时间窗协调G1+O6重定向、布局变体与物体反馈；区分参考、独立电机回放、真实任务。
