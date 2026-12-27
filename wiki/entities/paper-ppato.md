---
type: entity
project_id: ppato-humanoid-object-interaction
arxiv: "2612.41247"
tags: [paper, humanoid, loco-manipulation, motion-retargeting, trajectory-optimization, simulation, unitree-g1]
status: draft
updated: 2026-12-26
original:
  - ../../sources/papers/ppato_arxiv_2612_41247.md
sources:
  - ../../sources/papers/ppato_arxiv_2612_41247.md
related:
  - ../methods/trajectory-optimization.md
  - ../methods/dynaretarget-sbto-motion-retargeting.md
  - ../tasks/loco-manipulation.md
  - ./paper-supermimic.md
  - ./nvidia-sonic.md
summary: "PPATO将预训练无物体全身跟踪策略放进每个候选仿真rollout，CEM只搜针对接触的关节残差；OMOMO 312片段87.2% vs DynaRetarget82.7%，H100单片段24.8s/s，10并行7.0s/s；下游8 clip PPO 89.1%仿真。缺论文引用的关键参数附录，未见官方实现。"
---

# PPATO：跟踪策略先验约束的全身轨迹优化

[论文](https://arxiv.org/abs/2612.41247)

| 机构 | ELLIS Institute Tübingen、马克斯·普朗克智能系统研究所、Tübingen AI Center、图宾根大学 |
|---|---|
| 作者 | Wenxuan Ma、Jens Beißwenger、Anna Manasyan、Georg Martius、Wieland Brendel |
| 版本 | v1，2026-12-24 |
| 开放情况 | 尚未找到独立项目页、代码或权重；正文引用的 gains/timestep Appendix 不在 PDF/HTML/source |
| 证据 | MuJoCo Warp，G1 29DoF rigid rubber hands；无真机验收 |

## 一句话定义

把已经能稳定跟踪人体参考运动的冻结控制策略放进每一次物理仿真 rollout，只在它的关节目标上寻找修正接触与物体的残差，然后把每段经过物理验证的轨迹用于下游策略学习。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PPATO | Policy-Prior-Anchored Trajectory Optimization | 策略先验锚定轨迹优化 |
| TO | Trajectory Optimization | 优化动态可行轨迹 |
| CEM | Cross-Entropy Method | 最优样本重拟合分布 |
| PPO | Proximal Policy Optimization | 下游强化学习 |
| MPKPE | Mean Per-Keypoint Position Error | 身体关键点平均位置误差 |

## 为什么重要

无物体全身 tracker 可以在反馈中维持身体姿态，却不一定抓住物体；直接优化所有关节则大量试验先解决站立平衡。PPATO 将这两件事拆开但仍在每一次物理 rollout 闭环耦合，作为生成可行训练数据的方法，而非训练完可处理任意物体的控制器。

## 核心原理

- 运动学参考含机器人关节角和物体姿态，冻结 SuperMimic（也可 SONIC/∇-PO）输入本体历史 + upcoming reference，输出 joint target。每个采样 roll-out 随状态重新推理 $u_t=clamp(\pi(o_t,g_t)+\delta_t)$。
- 29维残差的方向分配：腿/腰15关节初始标准差0.03rad vs直接搜索0.10；上肢0.20 vs0.08rad，bound1.5 vs0.6rad。维数并没减少，只限制有效搜索范围。
- CEM 每次512样本、8迭代、32 elites，10 knots×0.1s=1s、50控制步；提交1 knot即0.1s，shift 最优 residual warm start，std floor 原值0.1。物理仿真频率及具体 PD gains 不可从控制步推断。
- cost 含物体表面64点、物体系手点及11 body points、grip contact force、残差幅度/平滑度，末步加权5。离线产生每片段状态与残差，再独立 PPO 训练多片段策略。PPO 不是 CEM 上在线叠加训练。

```mermaid
flowchart LR
    A["人体与物体参考轨迹"] --> B["运动学重定向"]
    B --> C["冻结动作跟踪策略"]
    B --> D["CEM residual 序列采样"]
    C --> E["每个候选闭环 prior + residual"]
    D --> E
    E --> F["MuJoCo Warp PD rollout"]
    F --> G["物体 / 身体 / 接触代价"]
    G --> D
    G --> H["最佳方案执行首 knot, shift warm start"]
    H --> I["物理精修状态与残差"]
    I --> J["独立 PPO 多片段跟踪"]
```

## 评测与重定向基线对比

| 条件 | 作者报告 |
|---|---|
| OMOMO 312箱体 clips | DynaRetarget 82.7% → PPATO87.2%，median物体位置/姿态3.9cm/8.7°→1.6cm/4.0°，MPKPE5.9→3.5cm |
| HiPHI 40对象77 clips前20s | 46.7%→53.2%，median6.5cm/15.5°→4.4cm/7.6°；mean位置误差反而32.9→47.2cm（掉落长尾） |
| prior消融 | 无prior59.9%、48 falls；单prior≤2.2%；三种prior+residual88.5–90.1%、0 falls |
| H100 16 clips timing | 单片段34.5→24.8 s/s约1.4×；十clip并行7.0 s/s约4.9×，非在线运行 |
| 8-clip PPO（每clip1024 episodes、一个种子） | own reference kinematic55.2%、DynaRetarget81.2%、PPATO89.1%；同原kinematic目标为55.2%、65.9%、86.3% |

离线 clip 成功=平均物体误差10cm/25°内，PPO=全时刻25cm/0.8rad且无终止；两组判据不相同，仿真不等于真机。Table1与Table4不同配置 PPATO87.2与88.5，保留原表不混合。真实抓取失败、掉落不能稳定恢复，小曲面和凹容器均难。

## 结论

在 whole-body tracker 已可靠覆盖参考的前提下，按关节组窄化 residual 搜索可生成更一致的物体交互参考。

- 优先比较真实 gain/torque-limit 条件，而不是硬约束缺失的 stiff PD。
- 物体精度、身体误差、跌倒、长尾失败分项统计；median 不能替代 mean 与失败分布。
- 批处理吞吐是 offline 造数据性能，不是 policy 运行频率；多clip PPO 是另一个训练环节。
- 8个训练 clip 的 PPO 不能证实新物体泛化，更不能证明真机。

## 源码运行时序图

不适用：没有找到作者可运行源码或权重。仅据原文 Algorithm 1 绘制上方方法图，不伪造代码调用流程。

## 工程实践与局限

可把此法与 [DynaRetarget](../methods/dynaretarget-sbto-motion-retargeting.md)、[SuperMimic](./paper-supermimic.md) 比较；精确 gains、物理 timesteps 和训练配置是公平复现的关键。当前 PDF十页、HTML 与 source tar 均无 §5.1 引用的 Appendix，暂保留 draft，等待作者发布。未独立运行实验。

## 参考来源

- [论文主文与缺失参数核查](../../sources/papers/ppato_arxiv_2612_41247.md)

## 关联页面

- [轨迹优化](../methods/trajectory-optimization.md)
- [DynaRetarget](../methods/dynaretarget-sbto-motion-retargeting.md)
- [移动操作](../tasks/loco-manipulation.md)
- [SuperMimic](./paper-supermimic.md)
- [SONIC](./nvidia-sonic.md)
- [动作重定向路线](../../roadmap/depth-motion-retargeting.md)

## 推荐继续阅读

- [PPATO 原文](https://arxiv.org/abs/2612.41247)
