---
type: entity
project_id: lingxiao-guo-gpt6-real2sim
project: https://github.com/lingxiao-guo/GPT6-real2sim
code: https://github.com/lingxiao-guo/GPT6-real2sim
repository_owner: lingxiao-guo
tags: [repo, real2sim, manipulation, mujoco]
status: complete
updated: 2026-12-15
original:
  - ../../sources/repos/gpt6-real2sim.md
sources:
  - ../../sources/repos/gpt6-real2sim.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-real2gym.md
summary: "三案例的智能体驱动 Real2Sim 复盘，公开脚本与保存的物理回放，明确区分渲染拟合与接触复演。"
---

# GPT6-real2sim · 三个机器人操作片段的智能体仿真重建复盘

## 一句话定义

用 MuJoCo 做接触动力学、Blender 做多视角渲染，在两个 DROID/Franka 片段和一个 ABC/YAM 双臂片段上对照原始视频与仿真结果。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RGB | Red, Green, Blue | 对照用的彩色相机图像 |
| NPZ | NumPy zipped archive | 保存数值轨迹和回放状态 |

## 为什么重要

同一套产物可分别回答相机和外观是否贴合、接触是否产生预期运动，以及物理参数是否真有唯一解释。失败案例有价值，不该被最终视频掩盖。

## 核心机制

作者先整理原始片段、数值回放与相机标定，把物体和机械臂配置成可仿真资产，再用多视图约束对齐，并比较候选物理参数下的接触复演。原始脚本与结果保留；复盘指出重标记实验的派生常量曾未随参数更新，以及拟合的有效摩擦不应等同于独立测量。

```mermaid
flowchart LR
    A["片段与标定"] --> B["资产与多视角对齐"]
    B --> C["MuJoCo 接触重跑"]
    B --> D["视觉参考重建"]
    C --> E["比较成功、误差和失败"]
    D --> E
```

## 工程实践

- DROID ep0 能通过接触完成转移，但落位有误差且缺少后续滚落；ep2 撬动被动杠杆成功，多视角对齐仅做稀疏检查；ABC/YAM 麦克风连续接触装配未成功，视觉参考拟合不是成功复演。
- 固定提交的 `real2sim_ep2/replay_viewer.py` 加载 MJCF 和已有 NPZ；无界面模式逐帧写入保存的关节状态，用 `mj_forward` 更新派生量并检查坐标有限。不是再次积分，重新跑动力学另走 `simulate.py`。

```mermaid
sequenceDiagram
    participant V as ep2 replay_viewer
    participant N as physics_replay.npz
    participant M as MuJoCo 模型
    V->>M: 从 scene.xml 加载
    V->>N: 读取保存的轨迹
    loop 逐帧检查
        V->>M: 写入 qpos 并调用 mj_forward
        M-->>V: 更新派生坐标并检查有限值
    end
```

## 局限

重建依赖原始数据及本地路径适配，不能把多视图案例算作严格单目证明。仓库有各资产来源与局部许可，但不授予统一项目许可。没有真机安全认证，本次未执行回放或重建。未找到证据将本项目或 Real2Gym 归为 oscli 视频源码。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Real2Gym](./paper-real2gym.md)

## 参考来源

- [官方仓库](https://github.com/lingxiao-guo/GPT6-real2sim) · [源码与复盘归档](../../sources/repos/gpt6-real2sim.md)

## 推荐继续阅读

先对照 README 的三行结果与 `real2sim_pipeline.md` 的失败分析，再比较拟合参考和接触复演。
