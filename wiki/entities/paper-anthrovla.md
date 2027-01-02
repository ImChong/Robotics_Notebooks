---
type: entity
project_id: anthrovla
arxiv: "2612.49157"
project: https://galaxygeneralrobotics.github.io/anthrovla/
tags: [paper, humanoid, loco-manipulation, action-chunking, vla, whole-body-control, unitree-g1, tsinghua, pku, galbot]
status: complete
updated: 2027-01-01
summary: "AnthroVLA 用双腕双踝显式末端表示、冻结 S0 和 anchored RTC 固定观测锚点及重表达承诺前缀，G1 真机四任务66/80成功。"
sources:
  - ../../sources/papers/anthrovla-arxiv-2612-49157.md
  - ../../sources/sites/anthrovla-project.md
original:
  - ../../sources/papers/anthrovla-arxiv-2612-49157.md
related:
  - ../methods/action-chunking.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./paper-real-time-chunking.md
  - ./workhorse-humanoid-loco-manipulation.md
  - ./paper-poinsot.md
---

# AnthroVLA：类人全身智能与锚定实时动作块

[论文](https://arxiv.org/abs/2612.49157) · [项目](https://galaxygeneralrobotics.github.io/anthrovla/)

## 一句话定义

S1只计划腕踝末端轨迹及手命令，冻结 S0 负责全身协调；A-RTC让每个动作块保持预测时的坐标系，下一块的已承诺动作先变换坐标再按实际时间索引接续。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| A-RTC | Anchored Real-Time Chunking | 移动本体锚点固定与实时块衔接 |
| BFM | Behavior Foundation Model | 可复用低层全身跟踪器 |
| PD | Proportional-Derivative | 关节目标反馈环 |
| DLS | Damped Least Squares | 腕误差到关节残差的阻尼逆映射 |

## 为什么重要

行走时，上位机预测的动作属于观测时的身体坐标系，执行时身体已经移动。异步只消除等待，不能保证新旧计划在同一空间位置接续。这个项目将四个末端给予 S1，以保留手物接触和落脚的任务语义；S0处理剩余关节。和[POINSOT](./paper-poinsot.md)五点控制不同，骨盆平面位姿仅用于前缀对齐而非 S0 的执行目标。

| 项目 | 内容 |
|---|---|
| 作者 | Xuchuan Chen、Zekun Qi、Yintianrun Zhang 等 |
| 机构 | 清华大学、北京大学、银河通用（Galbot） |
| 本体 | 29-DoF Unitree G1 + BrainCo Revo2 |
| S1/S0 | Qwen3.5-2B + Flow Matching，冻结稀疏关键点 BFM |
| 资源 | 论文与项目页已公开；截至2027-01-01没定位独立源码、模型或完整训练数据 |

## 核心原理

```mermaid
flowchart TD
    A["头腕相机 指令 四帧关键状态"] --> B["S1 VLM 与流匹配动作头"]
    H["5万小时人类手部第一视角数据"] --> B
    M["机器人和人动作微调"] --> B
    B --> C["20关键帧 腕踝 手命令 骨盆平面前缀"]
    O["IMU与关节编码器 支撑脚里程计"] --> D["A-RTC 固定观测锚点 重表达承诺前缀"]
    C --> D
    D --> E["50Hz 插值与时间同步 末端目标"]
    F["4000+小时重定向人体动作训练"] --> G["冻结 S0"]
    E --> G
    O --> G
    G --> I["关节PD目标加腕部PI补偿"]
    I --> J["G1闭环"]
    J --> O
```

S1预训练仅手部第一视角轨迹（约5万小时），直接测得腕踝的人机数据微调。S0用超4000小时人体动作训练8种稀疏命令模式，四点模式部署后不再因任务重新训练。腕 PI+DLS 微调PD目标（非改权重），仿真腕位置40→21mm。20ms控制步，关键帧60ms，20关键帧约1.2秒，四次去噪积分，状态历史4关键帧。每40步请求周期约800ms。

**固定 anchor 与承诺前缀**：记 A_k 为块k观察时的重力对齐、航向保持的身体坐标；新块前缀不是复制原始数值，而是 A_(k+1)^(-1) A_k 作用于旧块目标，随后固定该前缀去噪。执行时从观察锚点转换到当前身体，按旧块已执行相位及实际到达时刻跳到对应索引，线性插值而非保持阶梯。P=5前缀覆盖240ms，d=3关键帧180ms，超出前缀后不保证无跳变。

**为什么同里程计比换更准的里程计重要**：相对坐标可消掉此前累计平面漂移，但块内相对漂移仍存在；训练标签和运行使用同一估计器，使系统性误差分布一致。支撑脚固定假设与IMU航向并未消失，不能推广至任意坡面或严重打滑。

## 工程实践

源码运行时序图不适用，未发现公开可运行实现。依据论文算法1可做离线算术契约：例如旧锚点在0m、目标1m，新锚点前移0.2m，则前缀应为0.8m（世界仍1m）；直接复制1m变为1.2m，产生0.2m偏差。该例仅说明坐标变换，不是实机测试。部署要同时记录观测时间、到达时间、当前块相位、坐标锚点与前缀覆盖边界。

## 实验与评测

真实4项任务各20回合，位置±20cm、各方法交错、顺序子任务人工评分、摔倒为失败，无时限。真机双系统在离板 RTX5090，图像/推理/通信分口径。

| 方法 | 垃圾/窗帘/衣柜/椅 | 平均 | 四任务链式 |
|---|---|---:|---:|
| GR00T N1.7 | 70/85/60/75% | 72.5% | 2/20 |
| 无人视频预训练 | 35/80/20/55% | 47.5% | 0/20 |
| AnthroVLA | 75/90/70/95% | 82.5%（66/80） | 8/20 |

| 执行器（同checkpoint仿真） | 交接二阶位置差 p95 | 与普通步比值 |
|---|---:|---:|
| 同步 | 123mm | 10.8 |
| 异步 | 116mm | 11.1 |
| Re-anchored RTC | 105mm | 9.7 |
| A-RTC | 10.6mm | 0.96 |

真机196开发run A-RTC 9.2mm/0.92，腕 jerk155 对遥操作621 m/s³，关节373对544 rad/s³。13,762块、13,348执行，S1推理p50/p95 80/147ms，观测到块到达139/159ms，S0观测到PD 3.7/4.5ms。报告晚到4.3%，不要从单个延迟百分位猜晚到定义。仿真固定延迟240/300ms对应P=5/6可精确衔接；不同里程计标签和部署造成267–363mm停止误差，统一0.6倍率仍97mm。接口消融四点93/93稳定、IK全身85/93、仅腕93/93但停止误差增大（48→65mm）。这些是仿真，不是假定真机统计。

## 结论

AnthroVLA的核心价值是末端表示配合移动坐标系实时执行，非只换一个VLA骨干。
- 观测锚点必须随块一起保留；换块先对齐坐标再对齐时钟。
- 测量交接二阶位置差、关节 jerk 和实际停止位置，不能只看成功率。
- 主机推理、观测到执行与50Hz底层周期是不同时间量。
- 保持训练标签与部署同一里程计；P=5/6是有明确时限的实验结果，不承诺任意延迟和硬件迁移。

## 与其他工作对比

在 G1 真机上，GR00T N1.7 与 AnthroVLA 的对照衡量四项任务的端到端完成率。判断锚定执行器对换块平滑性的影响，应看同一检查点下同步、异步和 Re-anchored RTC 的仿真对照，使用换块时的二阶位置差。

## 局限与风险

任务各有200机器人/1000人示范，非零样本全任务泛化；真实环境变化有限，其他执行器大多仿真对照；网页3D日志显示做过平滑与几何拟合，不等于原始轨迹。官方完整代码和权重未见公开，未独立运行或验证真实硬件。

## 关联页面

- [Action Chunking](../methods/action-chunking.md)、[全身跟踪](../methods/whole-body-motion-tracking.md)、[Loco-Manipulation](../tasks/loco-manipulation.md)
- [RTC](./paper-real-time-chunking.md)、[Workhorse](./workhorse-humanoid-loco-manipulation.md)、[POINSOT](./paper-poinsot.md)
- [Loco-Manipulation 纵深](../../roadmap/depth-loco-manipulation.md)

## 推荐继续阅读

- [原文与附录](https://arxiv.org/html/2612.49157v1)
- [官方项目](https://galaxygeneralrobotics.github.io/anthrovla/)

## 参考来源

- [论文通读](../../sources/papers/anthrovla-arxiv-2612-49157.md)
- [官方项目归档](../../sources/sites/anthrovla-project.md)
