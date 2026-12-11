---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: booster-deploy
code: https://github.com/BoosterRobotics/booster_deploy
original:
  - ../../sources/repos/booster_deploy.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/booster_deploy.md
summary: "加速进化 开源项目 booster_deploy（部署运行时）：策略部署运行时：加载训练策略、下发关节命令…"
institutions:
  - booster
---

# booster_deploy

## 一句话定义

**booster_deploy** 是 [加速进化](https://github.com/BoosterRobotics) 公开的 **部署运行时** 开源项目：策略部署运行时：加载训练策略、下发关节命令

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

启动脚本先导入并解析已注册的任务配置，再为 MuJoCo 或 ROS 2 真机建立控制器。两条路径使用相同的策略封装，但状态和关节命令经不同通道。

| 字段 | 内容 |
|------|------|
| 机构 | 加速进化 |
| 类别 | 部署运行时 |
| 官方组织 | https://github.com/BoosterRobotics |

## 工程实践

- 对同一关节顺序和初始状态做仿真验证，检查模型的观测维度、动作缩放、策略周期与硬件配置是否一致。后缀选择 TorchScript 或 ONNX，ONNX 路径使用 CPU provider；模型能加载不能说明控制接口一致。
- DDS 真机通道与 MuJoCo 进程内状态是不同数据路径；分别检查观测到命令的耗时。固定 README 的前置表写固件 ≥1.7.2，而后文写 ≥1.4，不能据此认定某旧固件可用。

## 局限与风险

- 本页只做静态核对。模式切换和退出行为还依赖固件提供对应接口；不把演示命令当作真机验收。

## 源码运行时序图

入口：`python scripts/deploy.py --task <TASK_NAME> --mujoco`（sim2sim）；机器人端为 `python scripts/deploy.py --task <TASK_NAME>`（sim2real，需 ROS 2 与 `booster_interface`）。

```mermaid
sequenceDiagram
    participant U as scripts/deploy.py
    participant REG as utils/registry.py + tasks/*
    participant MJ as MujocoController (mujoco_controller.py)
    participant PT as BoosterRobotPortal (booster_robot_controller.py)
    participant BC as BoosterRobotController（mp.Process 子进程）
    participant POL as LocomotionPolicy (tasks/locomotion/locomotion.py)
    participant RUN as policy_runner.create_policy_runner
    participant BOT as 机器人 /low_state、joint_ctrl、booster_rpc_service

    U->>REG: pkgutil.walk_packages 导入 tasks，各任务 register_task
    U->>REG: get_task(--task) 得 ControllerCfg
    alt --mujoco
        U->>MJ: MujocoController(task_cfg).run()
        MJ->>POL: BaseController.__init__ 构造 policy
        POL->>RUN: 按后缀选 TorchScript 或 ONNX Runtime
        loop viewer 运行中
            MJ->>MJ: update_state 读 mj_data
            MJ->>POL: policy_step -> inference
            POL->>RUN: 观测历史 -> 动作
            MJ->>MJ: ctrl_step: PD 力矩 + decimation 次 mj_step
        end
    else 真机
        U->>PT: with BoosterRobotPortal(task_cfg) as portal: portal.run()
        PT->>BOT: 创建 low_cmd 发布器、订阅 /low_state
        PT->>BOT: 等遥控器 X 与首帧 low_state，先发一帧保持指令，再经 booster_rpc_service 切 Custom 模式
        PT->>BC: mp.Process(inference_process_func)
        BC->>POL: BoosterRobotController -> 构造 policy
        POL->>RUN: create_policy_runner
        loop 每个 policy_dt
            BOT-->>PT: _low_state_handler 写 synced_state / synced_command
            BC->>PT: update_state 读 synced_state
            BC->>POL: policy_step -> inference
            BC->>BOT: ctrl_step 填 motor_cmd 的 q/kp/kd 并 publish
        end
        PT->>BOT: 退出时 RPC 切 exit_mode（默认 walking，异常 damping）
    end
```

图依据：BoosterRobotics/booster_deploy@7bb1462，读过 `README.md`、`scripts/deploy.py`、`booster_deploy/controllers/{base_controller,mujoco_controller,booster_robot_controller}.py`、`booster_deploy/utils/{policy_runner,registry}.py`、`tasks/locomotion/locomotion.py`（`beyond_mimic` 任务的 `register_task` 仅见 grep，未细读）。真机路径中 `prepare_mode="walking"` 的"先跑零指令行走策略、按 A 后切任务策略"分支未画。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照运行时的输入、输出与资源。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解策略与执行接口。

## 参考来源

- [booster_deploy 源码归档](../../sources/repos/booster_deploy.md)（<https://github.com/BoosterRobotics/booster_deploy>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：BoosterRobotics/booster_deploy@7bb1462，读过 README.md、scripts/deploy.py、booster_deploy/controllers/{base_controller,mujoco_controller,booster_robot_controller}.py、booster_deploy/utils/{policy_runner,registry}.py、tasks/locomotion/locomotion.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [加速进化 官方组织](https://github.com/BoosterRobotics)

## 一手源码核对（2026-12-12）

本页使用 [固定提交 `7bb1462e`](https://github.com/BoosterRobotics/booster_deploy/tree/7bb1462e2ac742eba5c01659b815e2e99fbe617f)；许可证为 Apache-2.0（附第三方许可说明）。代码与依赖范围详见归档，未运行。
