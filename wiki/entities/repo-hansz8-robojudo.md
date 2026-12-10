---
type: entity
status: complete
project_id: repo-hansz8-robojudo
updated: '2026-12-10'
tags:
- repo
- github
summary: HansZ8/RoboJuDo 的仓库级技术解析；记录其 Controller-Environment-Policy 三层解耦架构、DoFAdapter 关节重映射、多策略插值切换及 run_pipeline.py 实机/仿真运行机制。
code: https://github.com/HansZ8/RoboJuDo
repository_owner: HansZ8
original:
- ../../sources/repos/repo-hansz8-robojudo.md
sources:
- ../../sources/repos/repo-hansz8-robojudo.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
- ./paper-loco-manip-161-096-from-w1.md
---

# RoboJuDo 仓库详情 | HansZ8/RoboJuDo

## 一句话定义

`HansZ8/RoboJuDo` 是将 Controller、Environment 与 Policy 三层解耦的人形机器人策略统一部署框架（FRoM-W1 项目组件），用于在 MuJoCo 仿真和 Unitree G1/H1、FFTAI Gr1T1 等实机平台上即插即用运行多种强化学习全身控制与运动跟踪策略。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DoF | Degree of Freedom | 机器人关节自由度（`PolicyWrapper` 使用 `DoFAdapter` 在环境与策略关节序间对齐） |
| WBC | Whole-Body Control | 全身控制，仓库所部署的 HugWBC、BeyondMimic、ASAP 等策略所属任务族 |
| PD | Proportional-Derivative | 策略动作输出经 `action + default_pos` 转换后发往仿真或电机的目标位置控制量 |
| ONNX | Open Neural Network Exchange | ProtoMotions、ASAP、KungfuBot2 等导出策略模型在 `assets/models/` 中采用的推理格式 |

## 为什么重要

强化学习人形机器人论文开源代码通常只包含训练脚本而缺少实机部署链路，或者将策略观测格式、机器人关节顺序与通信 SDK 硬编码耦合在一起。`RoboJuDo` 通过统一的 `RlPipeline` 抽象与 `DoFAdapter` 自由度适配器，让 Unitree 官方策略、ASAP、BeyondMimic、TWIST、KungfuBot2 与 ProtoMotions Tracker 等异构策略能够共用同一套 MuJoCo 环境或 `UnitreeCpp` 实机接口，并支持在运行中按插值方式安全切换行走与模仿动作策略。

## 核心机制与资料入口

根据 `pyproject.toml`、`robojudo/pipeline/` 与 `scripts/` 源码，框架由三层解耦组件及流水线调度器组成：

1. **配置与多模式流水线（`robojudo/pipeline/pipeline_cfgs.py`）**：基于 Pydantic 校验定义三种配置：`RlPipelineCfg`（单策略部署）、`RlMultiPolicyPipelineCfg`（多策略热切换）与 `RlLocoMimicPipelineCfg`（Locomotion 与 MotionMimic 间插值切换，支持配置上肢自由度覆盖 `upper_dof_override_indices`）。
2. **自由度适配与闭环步进（`robojudo/pipeline/rl_pipeline.py`）**：`PolicyWrapper` 在初始化时构建 `obs_adapter` 与 `actions_adapter`（`DoFAdapter`），自动对齐策略关节顺序与环境 `dof_cfg`；`RlPipeline.step()` 依次采集 `env_data` 与 `ctrl_data`，推理 `pd_target`，检测 `[MOTION_DONE]` 回调后切回默认站姿或执行线性渐出（blend-out），然后调用 `env.step(pd_target, hand_pose)` 并支持渐入（blend-in）。
3. **CLI 运行入口（`scripts/run_pipeline.py` & `scripts/run_tracker_pipeline.py`）**：`run_pipeline.py -c <config>` 读取配置并实例化对应 `pipeline_type`；实机模式下调用 `pipeline.prepare()` 上电过渡，仿真模式下先保持默认姿态等待按键 `R` 启动；在 `aarch64`（Jetson 等板载平台）自动设置 `OMP_NUM_THREADS=1`，并在非全速实机循环中监控帧延迟，超时 `< -0.2s` 触发 `env.shutdown()` 安全退出。`run_tracker_pipeline.py` 额外提供 `--onnx-path`、`--motion-path` 与 `--motion-index` 命令行覆盖参数以运行 ProtoMotions 跟踪策略。

### 项目流程

```mermaid
flowchart LR
    A["CLI 启动 (run_pipeline.py / run_tracker_pipeline.py)"] --> B["ConfigManager 加载 RlPipelineCfg"]
    B --> C["初始化 Environment (MuJoCo / UnitreeCpp)"]
    B --> D["初始化 CtrlManager (手柄 / 键盘 / 动作序列)"]
    B --> E["PolicyWrapper + DoFAdapter 对齐关节自由度"]
    C --> F["RlPipeline.step() 闭环控制"]
    D --> F
    E --> F
    F -->|"sim: 按 R 触发 / real: prepare() + 帧超时保护"| C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "scripts/run_pipeline.py"
    participant Cfg as "ConfigManager"
    participant Pipe as "RlPipeline (rl_pipeline.py)"
    participant Env as "Environment (MuJoCo / Real)"
    participant Ctrl as "CtrlManager"
    participant Pol as "PolicyWrapper (DoFAdapter)"

    CLI->>Cfg: get_cfg(args.config) 获取 RlPipelineCfg
    CLI->>Pipe: pipeline_class(cfg) 初始化并执行 self_check() 预热 10 步
    alt 实机模式 (not cfg.env.is_sim)
        CLI->>Pipe: prepare() 平滑过渡至初始位姿
    else 仿真默认姿模式
        CLI->>Pipe: _set_default_pose_mode(True) 等待按键 R
    end
    loop 按 policy.freq 周期循环
        CLI->>Pipe: step()
        Pipe->>Env: update() 与 get_data() 获取关节角/IMU
        Pipe->>Ctrl: get_ctrl_data(env_data) 获取遥控或键盘命令
        Pipe->>Pol: get_observation() -> get_pd_target()
        Pol-->>Pipe: 经 DoFAdapter 映射后的 pd_target
        Pipe->>Env: env.step(pd_target, hand_pose)
        Pipe->>Pipe: post_step_callback() 与 motion done / blend 检查
        Note over CLI,Env: 实机模式若单步超时 >0.2s 则调用 env.shutdown()
    end
```

图依据：`scripts/run_pipeline.py`、`scripts/run_tracker_pipeline.py`、`robojudo/pipeline/pipeline_cfgs.py` 与 `robojudo/pipeline/rl_pipeline.py`。

## 工程实践

- **Python 与板载环境**：`pyproject.toml` 要求 `Python >= 3.11`，项目版本 `1.5.0`；在 Jetson 等 `aarch64` 机载计算单元运行入口脚本会自动将 `OMP_NUM_THREADS` 设为 `1` 以避免多线程争抢导致掉帧。
- **模块发布状态核对**：截至提交 `70144b3`，README 路线图勾选已开源 BeyondMimic、ASAP、KungfuBot2、TWIST 与 ProtoMotions 支持，而 `HugWBC` 与 `GMT` 在路线图中仍标注为待完整释放（`assets/models/` 中已放置部分权重路径）；使用前需先核对目标策略对应的 `Policy` 类及 PHC 子模块依赖。

## 局限

- 本页是对固定提交 `70144b3` 的静态源码与配置核对，未执行 MuJoCo 仿真步进或连接 Unitree G1/H1 实机进行策略回放与安全测试。
- README 顶部同时出现 `CC-BY-NC-4.0`（链接）与 `CC-BY-4.0`（徽标文字）表述差异，正式使用或二次分发前须直接以仓库 `LICENSE` 文件与所涉第三方策略权重（如 `assets/models/`）许可协议为准。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)
- [独立关联资料](paper-loco-manip-161-096-from-w1.md)

## 参考来源

- [上游 GitHub](https://github.com/HansZ8/RoboJuDo)
- [核对的 README](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/README.md)
- [scripts/run_pipeline.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/scripts/run_pipeline.py)
- [robojudo/pipeline/rl_pipeline.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/robojudo/pipeline/rl_pipeline.py)
- [robojudo/pipeline/pipeline_cfgs.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/robojudo/pipeline/pipeline_cfgs.py)
- [档案与版本信息](../../sources/repos/repo-hansz8-robojudo.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
