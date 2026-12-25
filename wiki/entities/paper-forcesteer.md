---
type: entity
tags: [paper, vla, rl, sac, contact-rich, compliance, force-torque, ustc]
status: complete
updated: 2026-12-24
project_id: forcesteer
arxiv: "2612.37085"
summary: "ForceSteer 冻结流匹配 VLA，在力历史条件下用低维分块自回归噪声引导与逐控制步导纳阻尼调节进行真机 SAC 后训练；五任务平均成功率 47.3%→81.3%。"
sources:
  - ../../sources/papers/forcesteer_arxiv_2612_37085.md
original:
  - ../../sources/papers/forcesteer_arxiv_2612_37085.md
related:
  - ../methods/admittance-control.md
  - ../methods/sac.md
  - ./paper-forcevla.md
---

# ForceSteer：力引导噪声与柔顺控制的真机 VLA 强化学习

## 一句话定义

保留预训练流匹配 VLA，通过力觉条件化的初始噪声选择改变动作，并在执行每个动作块时实时调整导纳控制的虚拟阻尼。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| F/T | Force/Torque | 末端六轴力和力矩 |
| TCN | Temporal Convolutional Network | 对 wrench 历史作时序编码 |
| SAC | Soft Actor-Critic | 离策略最大熵强化学习 |
| SR | Success Rate | 任务成功率 |

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 中国科学技术大学（含苏州高等研究院）；南伊利诺伊大学爱德华兹维尔分校；天一交通科技（Tianyi Transportation Technology Co., Ltd.） |
| 作者 | Yuxuan Xiao、Changtong Chen、Yao Li、Shuai Shao、Weikai Shi、Zhimeng Zhao、Meng Wang、Ruoyu Pang、Jianmin Ji、Yanyong Zhang |
| 版本 | arXiv v1，2026-12-22 |
| 基座 | ForceVLA（低接触装配）、TA-VLA（持续施力插入） |
| 机器人 | Monte 双臂平台、每臂 7-DoF xArm、末端法兰 F/T Sensor |
| 开源 | 2026-12-24 未核实官方项目页、训练代码、权重、数据 |

## 为什么重要

插装阶段视觉难以直接观察微小接触和摩擦。大模型以动作块为单位更新，道具接触却可能在块内发生变化。此方法把生成先验与力觉反应分开，只优化小网络，保留原有 VLA 技能，并避免每次接管都需要重新训练大模型。

## 流程总览

```mermaid
flowchart TD
    W["最近20次重力补偿六维 F/T"] --> T["TCN 力觉时序特征"]
    O["视觉、本体状态"] --> X["多模态条件"]
    T --> X
    X --> A["因果 Transformer 分块噪声策略"]
    A --> N["完整 latent noise"]
    N --> V["冻结流匹配 VLA"]
    V --> C["32步动作候选，执行前20步"]
    W --> D["阻尼网络：六轴虚拟阻尼"]
    C --> R["导纳控制：修正末端参考"]
    D --> R
    R --> P["机器人与接触环境"]
    P --> W
    P --> B["自主 buffer + 人工接管 buffer"]
    B --> Q["动作 critic，输入动作与阻尼"]
    Q --> S["噪声 critic 蒸馏动作价值"]
    S --> A
    S --> D
```

## 核心机制

1. 最近 20 个重力补偿的末端 wrench（3D force + 3D torque）组成观测历史，经 TCN 后与视觉、本体特征融合。语言任务条件由冻结的基座 VLA 使用，不把力传感器读数误当语言 token。
2. 基座预测 32 步×32 维动作；论文将完整噪声摊平为 D 维向量，理论上对应 1024 个维度，分成连续等长块，自回归 Transformer 每次条件于先前生成块与观测；未给出确切分块数。冻结的流匹配网络依据噪声和条件生成整段参考轨迹，执行前 20 步。
3. 动作 critic 对实际生成动作、阻尼及观测估值；噪声 critic 从动作 critic 蒸馏值信号，两者均接收阻尼。SAC 只优化辅助噪声策略、critic 与阻尼网络；不是直接 PPO 微调全部 VLA。
4. 导纳方程 $M\ddot{x}+B\dot{x}+K(x-x_{ref})=w-w_{target}$：六轴末端参考来自策略，实测与目标 wrench 差驱动运动修正。阻尼网络输出六个虚拟阻尼分量，每控制步更新，区别于 VLA 首次生成整块动作。低接触任务目标 wrench 为零；持续施力任务目标力分量来自 TA-VLA。
5. 奖励包含任务步惩罚（成功终止为 0）、超阈值力/力矩平方惩罚、相邻采样 wrench 变化与末端 jerk。人工接管时立即废弃未执行动作尾部，释放后用当前观测重新生成；分别存储自主与人类纠正 buffer，通过动作 critic 吸收修正，不需要动作到噪声的逆映射。

## 评测证据

Monte 双臂每臂使用腕部 RGB-D、六轴 F/T 传感器及共享头部相机，论文给出机器人 30 Hz；不是 VLA 推理本身 30 Hz。除另说明外，每方法每任务 30 次真机试验。

## 与基座策略和 DSRL 对比

| 任务（作者表 I） | 基座 SR | ForceSteer SR | 基座 MaxF (N) | ForceSteer MaxF (N) |
|---|---:|---:|---:|---:|
| 安装齿轮 | 80.0% | 100.0% | 18.0 | 7.2 |
| 组装齿轮 | 20.0% | 50.0% | 22.9 | 11.7 |
| 组装零件 | 23.3% | 60.0% | 34.1 | 14.6 |
| USB 插入 | 40.0% | 100.0% | 18.6 | 20.1 |
| 插头插入 | 73.3% | 96.7% | 16.7 | 20.3 |

五任务平均 47.3→81.3%；前三项低接触任务平均 SR 41.1→70.0%，MaxF 25.0→11.2 N。MaxF 是**每次试验的最大重力补偿力模长再平均（含全部试验）**，不是每周期平均力，也不是力传感器精度。插入任务的施力必须足够，后二项 MaxF 上升不能直接读作失败。

表 III 去掉分块自回归结构、Transformer 或历史力信息均使组装零件和 USB 插入 SR 下降。表 IV 去掉导纳控制后，组装零件 60→20%、峰值力 14.6→24.1 N，USB 100→43.3%；固定阻尼时分别 23.3%、63.3%。图 4 的插入示例在轴向接触力峰值附近阻尼增大，不能作为整个系统稳定性证明。表 II 对比 DSRL 相同基座时 ForceSteer 仍较高，但未独立复现。

## 结论

真机结果支持力历史噪声引导和块内柔顺调节的组合思路，但公开证据范围限于五项接触任务。

- 若 SDK 支持冻结 VLA，明确区分动作生成入口、实际块执行与导纳参数更新的接口。
- 按力传感坐标系、重力补偿、时间戳和控制频率核对 F/T 数据。
- 接管要使旧动作块失效，而非结束遥操后继续播放残余指令。
- 装配与插入应按各自目标力要求验收；同时报告成功率和峰值力分布。
- 阻尼范围、截止条件、硬件保护与端到端时延需独立核验；未公开实现不可宣称已复现。

## 源码运行时序图

**不适用：** 论文及摘要未列公开实现和 checkpoint，检索未验证官方代码；上图来自论文 Fig. 2 与 §§III–IV。

## 工程实践

先记录带时间戳的逐控制步 F/T、阻尼和动作块执行位置，验证接管后旧块不再下发，再比较固定阻尼与学习阻尼的轨迹和力峰值。

## 局限与风险

未给出可直接复用的全量训练配置和动作索引、分块数、精确 VLA 查询延迟与控制器采样细节，不能仅凭 30 Hz 反推电机内环频率。奖励惩罚属于训练目标而非经过证明的硬件安全保证。真机数据采集预算、模型跨任务跨本体泛化仍需进一步核验。

## 关联页面

- [导纳控制](../methods/admittance-control.md)
- [SAC](../methods/sac.md)
- [ForceVLA](./paper-forcevla.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文全文来源归档](../../sources/papers/forcesteer_arxiv_2612_37085.md)

## 推荐继续阅读

- [ForceSteer v1](https://arxiv.org/html/2612.37085v1)
- [ForceVLA 原文](https://arxiv.org/abs/2505.22159)
- [DSRL 原文](https://arxiv.org/abs/2506.15799)
