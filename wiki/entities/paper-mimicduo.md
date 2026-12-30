---
type: entity
project_id: mimicduo
arxiv: "2612.45358"
project: https://mimicduo.github.io/
code: https://github.com/mimicduo/MimicDuo
weights: https://github.com/mimicduo/MimicDuo/releases/tag/v0.1.0
tags: [paper, humanoid, motion-tracking, differentiable-physics, reinforcement-learning, unitree-g1, tsinghua, sjtu, berkeley]
status: complete
updated: 2026-12-30
summary: "MimicDuo 用同一特化可微物理引擎在长时域发现漂移，在短时域从真实到达状态解析反传纠偏，不训练世界模型。"
original:
  - ../../sources/papers/mimicduo-2612-45358.md
sources:
  - ../../sources/papers/mimicduo-2612-45358.md
  - ../../sources/sites/mimicduo-project.md
  - ../../sources/repos/mimicduo.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
  - ./paper-mimicnow.md
  - ./paper-xmimic-xsoma-2611-20452.md
---
# MimicDuo：可微物理与策略协同设计的分钟级人形动作跟踪

[论文](https://arxiv.org/abs/2612.45358v1) · [项目](https://mimicduo.github.io/) · [CUDA](https://github.com/mimicduo/MimicDuo) · [ROCm](https://github.com/mimicduo/MimicDuo-ROCm) · [Metal](https://github.com/mimicduo/MimicDuo-Metal)

## 一句话定义

通过特化 G1 的 MotrixGrad 可微动力学，让全库长时域前向发现偏差、短时域带解析梯度的策略更新负责修复偏差，二者传递失败前实际状态而非长梯度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PD | Proportional–Derivative | 跟踪关节残差目标 |
| SAPO | Stochastic Analytic Policy Optimization | 最大熵解析策略优化 |
| VJP | Vector–Jacobian Product | 伴随反向计算 |
| EMA | Exponential Moving Average | 交付策略权重平滑 |
| MPJPE | Mean Per-Joint Position Error | 局部/全局位置误差 |
| scON | Self-Collision On | 独立评估启用身体自碰撞力 |

## 为什么重要

平均回报逼近饱和时，少量全局漂移导致的尾部失败仍可能存在。MimicNow 用学习型世界模型筛查和优化、物理仿真验证；MimicDuo 让前向筛查与解析梯度发生在同一特化物理模型内，免于另外拟合世界模型及两空间状态转换。

## 核心原理

- 一个控制周期 20 ms，四个 5 ms 子步；固定 G1 拓扑稀疏 Newton–Cholesky 同时求解关节限位、PD 饱和与足地冲量。采用隐式伴随线性求解而不是对所有 Newton 迭代展开，减少内存。训练身体自碰撞只通过胶囊间隙梯度（腿 36 mm margin），并非真实自碰撞力；独立评估开启。
- 长时域由确定性策略从第 0 帧执行，收集跌倒前到达的 q、v、历史与参考相位。每轮 25% 的库加失败/临界片段；Thompson 选择分支状态，继续状态流提供部署状态分布；极少失败时仍采样较宽难尾部。
- 从这些状态切分 12→24 步可微短窗（0.24→0.48 s），随机策略直接接收解析梯度，双 32-bin HL-Gauss 价值网络补窗外回报；2300 更新切换。对称子空间块化计算减少算术，EMA 权重每个里程碑交付。近终止平滑惩罚只进 actor 目标，不改 critic 回报尺度。

## 流程总览

```mermaid
flowchart TD
    A["129514 段参考动作 + 离线先验"] --> B["长时域确定性前向筛查"]
    B --> C["失败前到达状态 + 本体历史池"]
    A --> D["短窗起点混合采样"]
    C --> D
    D --> E["MotrixGrad 12 或 24 步闭环"]
    E --> F["解析伴随梯度 + 终端分布价值"]
    F --> G["更新策略及 EMA"]
    G --> B
    G --> H["独立 MuJoCo-Warp scON/scOFF"]
    G --> I["50 Hz 实机目标输出"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as configs/train.sh
    participant C as train/cli.py
    participant R as MimicDuoTrainer
    participant E as BonesFastExam
    participant P as OracleBranchManager
    participant M as G1CudaSim wheel
    S->>C: 数据路径、先验和参数
    C->>R: 初始化与 warmup_and_capture
    loop 训练迭代
        C->>R: step_iter
        R->>P: 注入分支状态并恢复历史
        R->>M: 短窗物理前向及隐式反向
        M-->>R: 解析梯度
        R->>R: 策略、价值、EMA 更新
        opt 到达筛查周期
            C->>E: run_exam
            E->>M: 长轨迹前向
            E-->>P: pre-failure 状态池
            E-->>C: 失败证据
        end
        C->>R: save_checkpoint 按里程碑
    end
```

## 部署接口

| 输入或输出 | 维度、频率 |
|---|---|
| 本体历史 | 10×93=930：每帧 29 关节位置、29 速度、3 IMU 角速度、3 投影重力、29 上一动作 |
| 骨盆相对目标姿态误差 | 6 |
| 局部运动学与参考偏差 | 224，14 个跟踪肢段 |
| 未来参考目标 | 8×68=544，偏移 0/1/2/3/8/16/28/44 帧，最长 0.88 s |
| Actor 原始观测 | 1704；未来目标编码 64，近 3 帧的 204 维额外直连 |
| Actor 输出 | 29 关节位置残差（叠加下一帧参考），50 Hz；物理 200 Hz，decimation=4 |
| Critic | 922 维特权状态，只训练期 |

## 评测与对比

单 RTX 5090，热编译缓存，从启动到权重写入，129,514 条包含镜像的动作，MuJoCo-Warp scON，3 seeds。

| 方法/时间 | 归一化回报 | 标准失败均值 | local/global MPJPE mm | 自接触率 |
|---|---:|---:|---:|---:|
| MimicDuo 85.4 s | 0.9663 | 0.7 | 17.99 / 67.63 | 0.32% |
| XMimic-v6 85.7 s | 0.9656 | 1.7 | 17.82 / 71.27 | 0.35% |
| MimicDuo 919.4 s | 0.9728 | 0 | 16.03 / 49.50 | 0.29% |
| MimicNow 官方 892.2 s | 0.9536 | 0 | 23.69 / 82.79 | 0.38% |

83.8 s 的早期 checkpoint 标准失败为 0/0/0，85.4 s 又有 1/0/1，说明零失败不是单调承诺。15.3 分钟 strict SR 99.999% 而非100%。全局 MPJPE 相对 XMimic-v6 降低30.55%。在16384环境纯物理前向 6.67 vs 1.28 M env steps/s（5.21×），端到端短窗训练吞吐1.81M/s，19.14 GiB峰值。未见 LAFAN1 40段回报0.8275且平均仍失败3.3；独立真机原地后空翻是定性验证。

## 结论

真正加速来自固定拓扑解析求解与两时域课程协同，不是只缩短动作窗口。

- 固定同一数据索引、初态、镜像口径、scON 与严格失败定义再比较训练时间。
- 0.32–0.36 s 短窗尾部失败难以消除；0.48 s 窗覆盖换脚和落地机械响应。
- 分开报告引擎吞吐、训练耗时、冷编译及独立评估；比较全局漂移、自接触率、分种子失败。
- 真机要求航向与未来参考接口对齐；没有全库真机统计。

## 工程实践与局限

CUDA、ROCm、Metal 有独立公开训练仓库；MotrixGrad 以固定 G1 二进制 wheel 发布，未确认可重生成其他拓扑内核的公开源码。BONES-SEED 需授权、MITNC-1.0 非标准 MIT。M5 Max 4k 更新476.4 s、单种子在3950更新 scON 零失败但4000更新2失败、不同内存口径；不能外推普通机器。台架和真机 SDK 接口未复跑。参考输入的未来轨迹必须由上游提供；不是直接接受图像/语言的 VLA。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [强化学习](../methods/reinforcement-learning.md)
- [MimicNow](./paper-mimicnow.md)
- [XMimic / XSoma](./paper-xmimic-xsoma-2611-20452.md)
- [RL 运控纵深](../../roadmap/depth-rl-locomotion.md)

## 推荐继续阅读

- [官方训练指南](https://github.com/mimicduo/MimicDuo/blob/9eadd5ae87c51e2543fe7a24aab0e457ec2076d5/docs/TRAINING.md)

## 参考来源

- [论文全文归档](../../sources/papers/mimicduo-2612-45358.md)
- [项目页归档](../../sources/sites/mimicduo-project.md)
- [三平台源码归档](../../sources/repos/mimicduo.md)
