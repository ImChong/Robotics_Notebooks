---
type: entity
project_id: metamorphysics
tags: [paper, robotics, manipulation]
status: complete
updated: 2026-12-29
arxiv: "2612.29337"
summary: "用同一物理引擎串联工位数字孪生、并行策略预演与 GPU 强化学习；可按训练阶段换接触抽象和求解器。"
original: ../../sources/papers/paper-metamorphysics.md
sources:
  - ../../sources/papers/paper-metamorphysics.md
  - ../../sources/repos/metamorphysics-pypi-0-1-27.md
  - ../../sources/repos/mmp-sgs-uwlab.md
related:
  - mujoco-warp.md
  - isaac-lab.md
  - newton-physics.md
  - ../methods/ppo.md
  - ./paper-sgs-2610-12465.md
  - ../methods/sim2real-transfer-workflow.md
---

# Metamorphysics：面向 Real2Sim2Real 的 GPU 物理引擎 / Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics

## 一句话定义

用同一物理引擎串联工位数字孪生、并行策略预演与 GPU 强化学习；可按训练阶段换接触抽象和求解器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MMP | Metamorphysics | GPU 物理引擎 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| GPU | Graphics Processing Unit | 图形处理器 |

## 为什么重要

同一框架能分别暴露仿真接触误差和训练吞吐问题，避免把一次策略预演当作行为兑现。

## 核心原理

将 Bullet 4 与 TDS 的关节动力学结合。工位先用标记、相机与机器人反馈标定和跟踪，随后复制场景，从同一帧初始化候选预演。接触可用分步软 PGS、预测接触和适配 DAT；训练时既可预编译固定拓扑动力学，也可在设备端将物理、环境、PPO 捕获进一张 CUDA Graph。物理课程改的是碰撞几何或求解器，而不是只改任务难度（§III–VI）。

```mermaid
flowchart LR
  A[标定工位并同步状态] --> B[克隆孪生并行预演或训练]
  B --> C[选择碰撞几何与求解器]
  C --> D[比较真实与模拟轨迹]
```

## 实验对比与复现边界

- 表 III：RTX 5090、4096 Go2 环境、500 次 PPO 更新。89 s（MuJoCo Warp + rsl_rl）→30.4 s（MMP baked + 同 learner）→5.93 s（MMP + CUDA/CUTLASS PPO）。15.0 倍是首尾两套 **整条训练栈** 的比较；纯物理 13.9 倍，环境步 9.4 倍。
- §VII-A、附录 F/H：Piper 一次快照用于 4096 次预演；半速开环回放复现重抓，不等于验证闭环插入或故障预警。孪生没有模拟实际移动的托盘。
- §VII-C/D：嵌套薄板最大精确重叠 0.0204 mm，略超 0.0200 mm 严格阈值。MicroDuck 课程节省 35.4% 循环时间，但单种子且不同评测的追踪误差变化方向不同。

- 附录 F 是另一组独立演示：从同一长方形销初态采样 2304 次，提起 2292 次，模拟完成 145 次（6.3%）；仅 7 个完成轨迹通过更严格的全接触对 1 mm 重叠筛查。挑选第 387 条只用于可视化，未由这次预演向真机发出抓取指令。
- 附录 E：PiPER 策略周期 40 ms，主机 CAN 调度 5 ms，驱动本地闭环；相机分别 30 和 15 Hz，不能把其中任何一个频率当成电机内环频率。附录 C 的 Wuji 优化 10.2 倍以未受争用的 Isaac Lab 中位数为分母，且每配置一枚训练种子。

## 软件预览 0.1.27

论文结论写代码将发布；现已核实作者发布的 [PyPI 0.1.27](https://pypi.org/project/metamorphysics/0.1.27/)。这一版的文件列表只有 Linux x86-64 的 CPython 3.11–3.14 wheel。实查 3.12 wheel，内有 CPU/CUDA 原生扩展、可阅读的 Python 示例，以及部分 CUDA 源文件；**没有核实到可下载的完整引擎源码包**。PyPI 说明提到从源码归档编译，但不能把构建说明当作已经发布的归档。PyPI 指向的 Bullet 4 主页当前未能公开访问。

- **已跑通：** Linux x86-64、CPython 3.12，运行 `python -I -m metamorphysics_examples render_boxes 3 3 3 --cpu --headless --steps 60`，27 个方块完成 20 帧预热及 60 帧测量，结束时没有方块中心低于地面。
- **未复现：** CUDA PPO、论文表 III 的 4096 环境速度，以及 PiPER 真机流程。预览版里的 PiPER 示例是仿真。GPU 兼容性须另查构建架构；发布指南列出的默认 wheel **构建目标**不含 RTX 3070 的 SM 86，不能据此承诺预编译包能在该卡上运行 CUDA。

### 源码运行时序图

按 0.1.27 wheel 内的 `metamorphysics_examples/__main__.py` 与 `render_boxes.py` 核对并运行了 CPU 路径。下图到原生绑定边界，不推断 wheel 内未公开的求解器实现。

```mermaid
sequenceDiagram
    participant CLI as 示例启动器
    participant Demo as render_boxes.py
    participant World as CPU World
    CLI->>Demo: 解析示例名并用 runpy 启动
    Demo->>World: 创建场景、注册形状并加入地面及方块
    Demo->>World: finalize
    loop 预热和测量，每帧按子步推进
        Demo->>World: step(dt)
    end
    World-->>Demo: 状态和接触统计
    Demo-->>CLI: 输出计时和方块高度
```

## MMP SGS UWLab：任务专用训练路径（2026-12-29）

[官方实现](https://github.com/metamorphysics/mmp_sgs_uwlab) 已公开训练、物理核、原环境评测和 checkpoint，不是原 Metamorphysics 论文完整引擎发布。UR7e M16 螺母旋入任务以原 UWLab 6caedf0 为验收裁判，专用 GPU 核、PPO、状态库及示范共同改变训练效率。

| 同一原环境 2048 回合 | 训练时长 | mean actions | 训练噪声 |
|---|---|---:|---:|
| 发布专家 | 4×L40S 124h（原曲线） | 93.0% | 94.0% |
| 移植 seed 5 | 1×RTX5090 18.7min | 90.6% | 93.3% |
| 移植前四阶段 | 11.7min | 89.5% | 93.3% |

约400倍时长不是纯引擎加速；同 RTX5090 原整环 10–12k 与移植平均 0.8M env steps/s（约70倍）；16.8B→0.90B 样本亦因示范/课程变化。原先 32768 reset states 已被收集，另有脚本示范。五阶段一次完整 seed；末阶段共享 GPU、提升小于作者约±1.3pp 的误差。两者仍有碰撞和接触差异；全部为仿真报告。

```mermaid
sequenceDiagram
    participant R as recipe.sh
    participant B as bridge
    participant T as build/train
    participant E as Environment and CUDA world
    participant S as score_original.sh
    participant U as UWLab evaluation
    R->>B: reset bank to training states
    loop physics curriculum 5 stages
        R->>T: run.sh and previous checkpoint
        T->>E: PPO action and advance physics
        E-->>T: observation reward and done
        T-->>R: checkpoint
    end
    S->>S: export_policy.py to NPZ
    S->>U: evaluate_policy.py original environment
    U-->>S: fixed seed success by family
```

原代码 `export_policy.py` 的 frame_matrix / scene_points 两套网格合成位姿 CPU 核验精度约 4e-15；未运行 GPU 或机器人。完整实验、时序、源码-权重-许可和作者证据边界见[归档](../../sources/repos/mmp-sgs-uwlab.md)。

## 结论

MMP 同时处理场景孪生和训练吞吐。

- 吞吐比较使用整条训练环路。
- 把策略预演、接触筛查和真机重放作为三层验收。
- 记录策略、总线、底层驱动的各自频率。

## 工程实践

试点可先对齐关节和接触模型，再比较预演、接触筛查及真机回放；保持 PPO 和模型宽度口径可追溯。

## 局限

真机示例为局部验证；部分课程比较只报告一个种子；训练速度不是端到端控制延迟。

## 相关页面

- [mujoco-warp](mujoco-warp.md)
- [isaac-lab](isaac-lab.md)
- [newton-physics](newton-physics.md)
- [ppo](../methods/ppo.md)
- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)

## 参考来源与推荐继续阅读

- [论文原文（arXiv v1）](https://arxiv.org/abs/2612.29337v1)
- [论文来源与核对范围](../../sources/papers/paper-metamorphysics.md)
- [PyPI 0.1.27 软件预览核对记录](../../sources/repos/metamorphysics-pypi-0-1-27.md)

## 关联页面

- [SGS](./paper-sgs-2610-12465.md)：原始 reset 采样任务与本次优化的验收口径。

- [纵深路线](../../roadmap/depth-real2sim.md)
