---
type: entity
project_id: quadarm-vla
arxiv: "2611.40244"
project: https://quadarm-vla.github.io/
tags: [paper, quadruped, loco-manipulation, vla, reinforcement-learning, cmu, bupt, xyz, baai]
status: complete
updated: 2026-12-27
summary: "QuadArm-VLA 用全身 RL 发现四足臂体协调并采集遥操作数据，再将轨迹先验迁移给腿部策略与机械臂 PD，微调 π0.5 预测12D结构化动作。"
original:
  - ../../sources/papers/quadarm-vla-arxiv-2611-40244.md
  - ../../sources/sites/quadarm-vla.md
sources:
  - ../../sources/papers/quadarm-vla-arxiv-2611-40244.md
  - ../../sources/sites/quadarm-vla.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/vla.md
  - ./paper-roboduet-loco-manipulation.md
  - ./paper-training-time-real-time-chunking.md
  - ./paper-alore.md
---

# QuadArm-VLA：四足机械臂全身移动操作的结构化动作接口

## 一句话定义

先用统一全身强化学习控制器发现臂体协调、生成参考并支持遥操作，再以机械臂关节 PD 和学习型腿部控制器重现协调轨迹，微调 VLA 通过结构化接口精确执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 全身控制 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| PPO | Proximal Policy Optimization | 控制器强化学习 |
| PD | Proportional-Derivative | 关节位置跟踪 |
| ERW | Effective Reachable Workspace | 满足误差阈值的可达体积 |
| TTRTC | Training-Time Real-Time Chunking | 训练时已承诺动作前缀条件化 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Zhiming Xu、Xu Li、Yi Zou、Lei Zhao、Jiawei He |
| 机构 | 卡内基梅隆大学、北京邮电大学、XYZ Embodied AI、北京智源人工智能研究院 |
| 论文 | [arXiv:2611.40244v1](https://arxiv.org/abs/2611.40244v1)，2026-11-30，20页含附录A–F |
| 项目页 | [QuadArm-VLA](https://quadarm-vla.github.io/) |
| 平台 | Unitree Go2 12腿关节 + ARX X5 6臂关节 + 夹爪；两RGB、Livox Mid-360S |
| 开源 | 论文承诺开源，官方站点尚无独立训练/部署代码、权重或数据入口 |

## 为什么重要

四足加机械臂没有自然同构人体动作可以直接重定向。用一个全身策略同时执行所有关节虽然容易遥操作，但厘米级残差和响应延迟会破坏开环 VLA。本文区分学习协调与精确执行，并把身体姿态、前视相机视角也纳入动作契约。

## 核心原理

1. **发现协调：** PPO 统一动作18D，命令为末端位姿与 base 速度。联合移动操作命令、两个价值头分别处理臂跟踪和腿部稳定、77,777可达姿态及困难目标。其 rollout 是替代人体参考的协调先验。
2. **采集：** VR 手柄给末端与夹爪，摇杆给底盘速度；操作者可实时修正误差，同时录下实际臂/安装座姿态和命令，前后两路 RGB 与状态按时间戳对齐。
3. **重表达：** 冻结统一 WBC，得到284,286段完整仿真参考；离线分阶段零相位滤波。学习腿部12D策略追踪参考的臂安装座roll/pitch、base速度，机械臂由6D关节PD。训练完整过渡而非仅终点或SLERP。
4. **VLA：** π0.5 学由双RGB、语言、本体13D状态预测12D动作块；TTRTC在训练时对已承诺前缀保持干净且不计损失，部署异步生成新块。

## 流程总览

```mermaid
flowchart TD
 C["末端位姿及 base 命令"] --> W["全18关节 PPO WBC"]
 W --> R["冻结策略采样完整协调参考"]
 R --> S["离线滤波与腿部12D PPO"]
 W --> T["VR遥操作：实际状态及命令"]
 T --> D["双RGB+语言+13D状态与12D标签"]
 D --> V["微调 π0.5 + TTRTC"]
 V --> H["12D动作块"]
 H --> A["6臂关节 PD + 夹爪"]
 H --> S
 S --> L["12腿关节目标与底盘稳定"]
```

## 部署输入输出与频率

| 接口 | 实际字段 |
|---|---|
| VLA 本体13D | 安装座roll/pitch/episode相对yaw 3，实测臂角度6，夹爪1，上一base速度命令3 |
| VLA 结构化12D | 臂目标6，安装座roll/pitch 2，夹爪1，base vx/vy/yaw-rate 3 |
| 末端对照10D | 相对chunk起点位置3、旋转向量3、夹爪1、base3 |
| 控制链 | Orin WBC 50Hz、SDK arm/leg 500Hz、VR命令30Hz、两相机30Hz |
| 推理 | π0.5 H=50、GR00T H=40；RTX4090 5积分步100ms/83ms；条件前缀0–10步 |

论文标H为1s/0.8s（依据50Hz控制）；附录同时称腕相机timeline样本与30Hz图像，同步/重采样实现未详述，复现须核对实际动作时间戳。上一速度命令是未测底盘速度的代理，不能与实测速度等同。

## 源码运行时序图

**不适用：** 尚未发现原作者发布的可运行模型/部署仓库。上述流程来自论文图2与附录D–F，并非运行源码的实测时序。

## 评测与对比

作者报告，真机5任务各10次，阶段进度可部分得分，不是完整成功率。

| 指标 | 结果与条件 |
|---|---|
| 仿真末端跟踪，表1 | πwbc 0.059m/0.265rad，RoboDuet 0.198m/1.371rad；OOD 0.185/0.744 vs0.264/1.231 |
| 仿真解耦，表2 | ERW 0.665→0.811m³，位置误差0.047→0.031m，姿态0.194→0.121rad；ERW为达3cm/5°阈值目标凸包体积 |
| 5任务真机 | 移动取放100%、推箱85%、抽屉80%、搬运100%、擦白板90%，平均进度91%；视觉扰动68%、物体布局62% |
| TTRTC单任务 | 去掉后取放90→33%、抽屉78→0%；说明连续命令对稳定移动重要 |
| 结构化动作 | 抽屉单任务 π0.5 40→78%，GR00T 0→62%；前者全参微调、后者冻结语言与视觉骨干，不能推广为通用排名 |
| 数据效率 | 2200示范多任务；900其他任务midtrain使搬运50条进度50→80%，100条达100%（直接微调需200）；推箱100条从0→65% |

附录A评分按顺序阶段3/4/5/3/6；每次只计已依次完成的阶段。去插值和SLERP虽然仿真跟踪接近，真机分别严重震荡和姿态过激。UMI-on-Legs 对照显示适配LiDAR延迟可改善现实稳定性，但前视相机随身体抬头偏移，实际VLA未完成评测任务；正则未逐任务调整。

## 结论

协调发现与部署执行可以拆分，前提是执行控制器继承真实的过渡和身体反馈，而不是只复制最终姿态。

- 用 PPO 教师生成可达且有动态协调的参考。
- 通过关节目标和安装座姿态减少 VLA 开环执行误差，并保留视角一致性。
- 同时检查仿真跟踪和实机任务阶段完整性，不能用单一稳态误差选策略。
- 用训练时承诺前缀与延迟匹配验证连续动作，分别报告推理、控制与通信时钟。
- 91%是平均任务进度，不能解读为91%任务全部成功。

## 工程实践与局限

建议用同一固定动作参考评估两控制器，分别记录原始目标、实测末端、安装座roll/pitch、命令时间与真实反馈，关注移动时的接触与稳定性。论文中的离线零相位滤波不可直接替作实时滤波（非因果）；无实测代码与权重无法直接复现。论文仅验证一款本体，依赖特定遥操作数据、未验证跨四足变体；图像扰动增广降低进度，难处理抽屉状态、擦拭残留等问题。独立复现、实际运行性能和完整成功率未核实。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [VLA](../methods/vla.md)
- [RoboDuet](./paper-roboduet-loco-manipulation.md)
- [TTRTC](./paper-training-time-real-time-chunking.md)
- [ALORE](./paper-alore.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文全文与附录核读](../../sources/papers/quadarm-vla-arxiv-2611-40244.md)
- [项目页原始内容核对](../../sources/sites/quadarm-vla.md)

## 推荐继续阅读

- [论文 PDF](https://arxiv.org/pdf/2611.40244v1) · [官方项目](https://quadarm-vla.github.io/)
