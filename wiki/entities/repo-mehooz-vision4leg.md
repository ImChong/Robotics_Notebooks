---
type: entity
status: complete
project_id: repo-mehooz-vision4leg
updated: '2026-12-10'
tags:
- repo
- github
summary: Mehooz/vision4leg 的独立仓库级详情；ICLR 2022 LocoTransformer 与 IROS 2022 MMDR 的 PyBullet 仿真训练及 Unitree A1 实机部署工具包。
code: https://github.com/Mehooz/vision4leg
repository_owner: Mehooz
original:
- ../../sources/repos/repo-mehooz-vision4leg.md
sources:
- ../../sources/repos/repo-mehooz-vision4leg.md
related:
- ../methods/sim2real-transfer-workflow.md
- ../methods/robot-policy-learning.md
---

# vision4leg 仓库详情 | Mehooz/vision4leg

## 一句话定义

`Mehooz/vision4leg` 是 ICLR 2022《LocoTransformer》与 IROS 2022《MMDR》的官方代码库，提供基于 PyBullet 与 `torchrl` 的四足视觉-本体跨模态强化学习/Visual-MPC 仿真训练套件，以及面向 Unitree A1 与 Intel RealSense 的实机部署与 TensorRT 加速链路。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MMDR | Multi-Modal Delay Randomization | 多模态延迟随机化，在仿真中随机注入视觉与本体延迟以弥合 Sim2Real 差距 |
| MPC | Model Predictive Control | 模型预测控制，本仓支持 `mpc_osqp` 底层求解与 Visual-MPC 上层指令生成 |
| TRT | NVIDIA TensorRT | 高性能推理引擎，`a1_hardware/convert_tensor_rt/` 支持将 PyTorch 策略转 FP16 加速 |
| IMU | Inertial Measurement Unit | 机载惯性测量单元，`PolicyWrapper` 读取其横滚/俯仰角及角速度作为本体输入 |

## 为什么重要

在视觉引导四足机器人穿越杂乱障碍场景时，深度相机（如 RealSense）与本体关节/IMU 存在显著的异步时延、盲区和噪声。`vision4leg` 给出了一整套“PyBullet 障碍地形与延迟随机化仿真 → Cross-Modal Transformer PPO 训练 → PyTorch/ONNX/TensorRT 实机 25 Hz 闭环执行”的完整开源工程闭环，其对 RealSense 深度对数压缩（`sqrt(log(clip(d, 0.3, 3)+1))`）与固定间隔抽帧历史缓存（`VisualHistory`）是早期视觉四足 Sim2Real 的经典基线。

## 核心机制与资料入口

仓库按“PyBullet 仿真环境 + `starter/` 训练脚本 + `a1_hardware/` 实机部署”组织：

- **底层仿真与 MPC 扩展（`setup.py`、`config/`）**：基于 Google `motion_imitation` 框架扩展，编译 `mpc_osqp` C++ 扩展（捆绑 OSQP 与 qpOASES）。`config/rl/` 按 `static`/`moving`/`challenge` 场景及延迟策略（`naive_baseline`、`frame_extract4*`、`locotransformer*`）组织 JSON 配置；`config/mpc/` 与 `config/mpc_vision_only/` 提供输出线/角速度的高层 Visual-MPC 配置。
- **跨模态 PPO 训练与查看（`starter/ppo_locotransformer.py`、`locotransformer_viewer.py`）**：调用外部 `torchrl` 中的 `LocoTransformerEncoder`、`GaussianContPolicyLocoTransformer` 与 `PPO`，以 `VecOnPolicyCollector` 并行采样 `64x64` 多帧深度图与本体状态历史训练策略。
- **Unitree A1 实机执行与 TensorRT 导出（`a1_hardware/`）**：`execute_locotransformer.py` 加载策略与 `_obs_normalizer_best.pkl` 均值/方差，构造 `RobotController`（包装 `unitree_legged_sdk` 编译出的 `robot_interface`）和 `A1RealSense`；`PolicyWrapper` 维护 3 帧本体历史和间隔 4 帧采样的 4 帧深度历史（`VisualHistory`），并将对称对角动作映射为 12 维目标关节角（配合 `clip_motor` 限幅）；`Executor` 依次执行热身、预定义站立（`move_to_stand`）、25/50 Hz 闭环线程（`main_execution`）和坐下（`move_to_sit`）。可选经 `convert_locotransformer_trt.py` 导出 FP16 ONNX 并用 `TRTPolicyWrapper` 在板端推理。

### 项目流程

```mermaid
flowchart LR
    Sim["PyBullet 环境 + mpc_osqp<br/>config/rl & config/mpc JSON"] --> Train["starter/ppo_locotransformer.py<br/>torchrl PPO + 延迟/盲区随机化"]
    Train --> Ckpt["导出权重与归一化器<br/>model_pf_best.pth + _obs_normalizer_best.pkl"]
    Ckpt --> TRT["可选 TensorRT 导出<br/>convert_locotransformer_trt.py -> ONNX/TRT"]
    Ckpt --> Exec["a1_hardware/execute_locotransformer.py<br/>PolicyWrapper + Executor 闭环控制 A1"]
    TRT --> ExecTRT["a1_hardware/execute_locotransformer_trt.py"]
```

## 源码运行时序图

以下基于 `starter/ppo_locotransformer.py` 与 `a1_hardware/execute_locotransformer.py` / `main_executor.py` 梳理仿真训练与实机执行两条核心运行链路：

```mermaid
sequenceDiagram
    autonumber
    participant Train as "starter/ppo_locotransformer.py"
    participant Sim as "get_subprocvec_env (PyBullet)"
    participant RL as "LocoTransformer + PPO (torchrl)"
    participant HW as "execute_locotransformer.py"
    participant Exec as "Executor (main_executor.py)"
    participant Wrap as "PolicyWrapper (rl_policy_wrapper.py)"

    Train->>Sim: "get_subprocvec_env(env_name, env_cfg, vec_env_nums)"
    Train->>RL: "构建 LocoTransformerEncoder, pf, vf 与 VecOnPolicyCollector"
    Train->>RL: "agent.train() 迭代采样与 PPO 更新"
    HW->>HW: "加载 params.json, _obs_normalizer_best.pkl 与 model_pf_best.pth"
    HW->>Exec: "Executor(realsense, robot_controller, policyComputer).execute()"
    Exec->>Exec: "start_thread() 采集传感器 & warmup_observations() & move_to_stand()"
    loop 25/50 Hz 控制循环 (main_execution)
        Exec->>Wrap: "get_action(robot_observation, curr_frame, depth_scale, last_action)"
        Wrap->>Wrap: "process_obs() 归一化本体/VisualHistory -> pf.eval_act() -> process_act()"
        Wrap-->>Exec: "返回 12 维关节目标角"
        Exec->>Exec: "prepare_position_cmd(Kp=40, Kd=0.4) -> robot_controller.set_action()"
    end
    Exec->>Exec: "stop_thread() -> move_to_sit() 并写入日志"
```

图依据：`starter/ppo_locotransformer.py`、`a1_hardware/execute_locotransformer.py`、`a1_hardware/control_loop_execution/main_executor.py` 与 `a1_hardware/control_loop_execution/rl_policy_wrapper.py`。

## 工程实践

- **外部依赖补充**：`vision4leg` 依赖作者独立的 `torchrl`（`RchalYang/torchrl`）实现以及需要自行在 `third_party/unitree_legged_sdk` 编译并拷贝到根目录的 `robot_interface.XXX.so` 动态库（实机部署时同时需安装 `librealsense`）。
- **硬编码路径与默认动作范围**：`execute_locotransformer.py` 中直接写了 `POLICYNAME`、`SEED_` 与 `EXECUTION_TIME = 8` 等实验变量，且 `PolicyWrapper` 注释提示均值/方差（`mean=1.25, var=0.425**2`）针对实机 RealSense 深度对数变换调校，部署其他模型或相机时必须检查并修改 `rl-policy/` 路径、通道数和 `action_range`。
- **实机安全参数注意**：`Executor` 在实机上运行前会循环发送零力矩读取并校验关节角合理性（`check_joint_angle_sanity`），然后插值站起再切换至策略循环；`PolicyWrapper` 提供 `clip_motor=True` 开关用于限制单步关节目标与当前角偏差。

## 局限

- 本页基于提交 `b8e3388` 的静态源码与配置文件核对，未编译 `mpc_osqp` / `unitree_legged_sdk`、未在 PyBullet 中运行训练或连接 Unitree A1 实机。
- **许可证混合与缺失说明**：GitHub 元数据无统一许可标识（`license: None`），仓库根目录无 `LICENSE` 文件，而 `setup.py` 声明为 `license='mixed'`（文件头保留 Google LLC Apache 2.0 声明，并捆绑 OSQP、qpOASES 与 Unitree SDK 等组件）；商业集成前须逐一核查各子模块协议。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/Mehooz/vision4leg)
- [核对的 README](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/README.md)
- [setup.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/setup.py)
- [starter/ppo_locotransformer.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/starter/ppo_locotransformer.py)
- [a1_hardware/execute_locotransformer.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/a1_hardware/execute_locotransformer.py)
- [a1_hardware/control_loop_execution/main_executor.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/a1_hardware/control_loop_execution/main_executor.py)
- [档案与版本信息](../../sources/repos/repo-mehooz-vision4leg.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
