---
type: entity
status: complete
updated: 2026-12-02
project_id: holomotion-2
arxiv: "2611.41643"
project: https://horizonrobotics.github.io/robot_lab/holomotion_2/
tags: [paper, humanoid, whole-body-control, motion-tracking, flow-matching, world-model, horizon-robotics]
original:
  - ../../sources/papers/holomotion_2_arxiv_2611_41643.md
sources:
  - ../../sources/papers/holomotion_2_arxiv_2611_41643.md
  - ../../sources/sites/holomotion-2.md
  - ../../sources/repos/holomotion-2.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/dagger.md
  - ./holomotion.md
  - ./paper-holomotion-1-5.md
  - ./paper-supermimic.md
summary: "HoloMotion-2 是地平线面向 Unitree G1 的统一全身执行器，将稀疏或稠密定时位姿作为约束，用流匹配补全运动并以可微世界模型做闭环后训练；论文对应 v2.1。"
---

# HoloMotion-2 技术报告（HoloMotion-2 Technical Report）

## 一句话定义

同一套全身策略接收单点、少量关键点或稠密全身指令，在每个控制周期生成短程状态与动作，只执行首个动作，再用新观测重算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 共享专家搭配按指令潜变量选择的专家 |
| BC | Behavior Cloning | 用稠密教师收集的轨迹做初始模仿 |
| DAgger | Dataset Aggregation | 学生访问状态后，由教师补标纠正轨迹 |
| RL | Reinforcement Learning | 用想象状态上的多步回报优化策略 |
| SR | Success Rate | 按任务类别或全体试次统计的成功率 |
| MPKPE | Mean Per-Keypoint Position Error | 关键点位置误差，必须注明对齐方式 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Liu Liu、Xihan Ma、Lulu Cao、Xuyuan Miao、Bo Zhang、Zhengchen Wu、Min Du、Kaihui Wang、Yucheng Wang、Zhizhong Su |
| 机构 | 地平线（Horizon Robotics）HoloMotion 团队 |
| 版本 | arXiv:2611.41643v1，2026-11-30；对应官方仓所述 v2.1 |
| 平台 | Unitree G1，29 自由度；标准策略 50 Hz |
| 数据与成本 | 训练目录有 1,313,050 段、2,970.80 小时；标准配置 8 张 RTX 5090、122.4 小时墙钟、979 GPU 小时 |

## 为什么重要

规划器常只给少量关键点及到达时间，不知道具体该怎么迈步、转身或保持平衡。这个模型把补全与执行合进同一个低层策略，同时保留稠密指令入口：接触操作可以继续给精细参考，而不必要求高层始终输出 50 Hz 全身动作。

## 核心机制

1. **同一指令格式。** 给各目标槽指定部位、局部目标位姿与剩余时间，并掩码未指定项。训练时特权后验额外读取完整参考，并通过对齐引导稀疏先验；部署模型用本体历史和指令估计稀疏先验，不运行特权后验。
2. **从稠密教师蒸馏。** 先对带掩码的教师状态—动作序列做 BC，再让学生闭环访问自己的状态，请教师标注短纠正片段并加入训练集。解码器用指令潜变量选择共享专家之外的两个专家，同一控制步的流积分复用路由；执行端只取预测动作序列首步。
3. **闭环物理后训练。** 用仿真交互拟合可微动力学；每次策略更新冻结动力学，从回放状态展开多步想象，把回报的梯度经动力学和流求解器传回稀疏先验与动作解码器。世界模型是训练组件，不是机上外部状态估计器。

```mermaid
flowchart TD
  teacher["稠密教师与完整参考"] --> supervise["BC + DAgger：掩码指令与纠正标签"]
  supervise --> prior["稀疏先验：当前指令与本体历史"]
  prior --> decoder["潜变量路由的 MoE 流解码器"]
  decoder --> state["短程状态—动作对"]
  state --> execute["执行首个关节目标并刷新观测"]
  execute --> prior
  simulator["仿真轨迹更新可微世界模型"] --> imagine["冻结世界模型，计算多步回报梯度"]
  state --> imagine
  imagine --> prior
  imagine --> decoder
```

## 评测结果与对比

| 场景 | 作者报告 | 解读 |
|---|---|---|
| HumanTracker 稠密跟踪 | 76.78% 类均 SR，90.04% 总体 SR；关节角误差 0.0580 rad | 2,500 段未见动作；总体按片段，类均按四类等权；关节 jerk 不为表内最低 |
| MotionChallenge BONES-SEED | 全程 XY 19.66 mm、XY+Yaw 19.08 mm、世界系 104.57 mm；总体 SR 99.27% | 129,561 段参考；语料包含 BONES-SEED，不是独立留出评测；ScaleBFM-M 的总体 SR 为 99.80% |
| 低频 5 点路标 | 混合间隔到达率 99.64%，世界系关键点误差 6.28 cm；METATRON G1 为 97.14% / 12.00 cm | 每次更新间隔从 0.2–1.0 s 选取；指标是仿真路标到达率，不是整项真机完成率 |
| G1 真机移动操作 | 取水 16/20，衣物交付 17/20 | 上游 HoloBrain-0.5 用任务示范训练并输出稠密指令；这是组合系统的成功率 |

表 2 和表 3 的坐标与输入也不同：HumanTracker 按参考骨盆原点表达目标并使用仿真骨盆朝向；MotionChallenge 不输入外部全局位置或根线速度。不要与 [HoloMotion-1.5](./paper-holomotion-1-5.md) 的榜单快照直接排名。

## 结论

该报告的主线是同一控制器处理不同稀疏度，而不是训练耗时更少或已经支持任意命令。

- 比较规划接口时先固定掩码、时限、坐标原点和路标更新频率。
- 同时记录类均与总体完成率、世界系误差与局部对齐误差，避免单个指标掩盖漂移。
- 对接机器人时拆分高层任务成功、局部跟踪和停止干预，不把仿真指标当部署验收。
- 979 GPU 小时含报告所列训练阶段内工作，不是 1.5 的预算；二者训练目标与记账口径不同。

## 工程实践

可先用公开 **v2.0** 工件核对上游接口与模型版本，再等待 v2.1 的验证入口。为稀疏和稠密指令分别留仿真测试，记录每个路标的目标时刻、实际到达误差和失稳；当前没有用本报告对应权重跑 GPU 或真机。

## 源码运行时序图

**不适用。** [固定版本发布核查](../../sources/repos/holomotion-2.md)显示报告对应的 v2.1 代码待发布。上图依据论文 Figure 1 和 §3，旧版演示或 1.5 基准入口不是 v2.1 源码。

## 局限与风险

- 目前的通用性限于统一运动约束接口，尚未原生实现自然语言或任意任务指令。
- 平地世界模型训练不等于通用接触建模；真实物体状态与接触目标仍是后续工作。
- 部署演示与论文数字不替代同一机器人、相同前置感知和固定停止规则下的独立验证。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md) · [DAgger](../methods/dagger.md)
- [HoloMotion-1](./holomotion.md) · [HoloMotion-1.5](./paper-holomotion-1-5.md)：同仓不同报告，训练与结果分别记录。
- [SuperMimic](./paper-supermimic.md)：可微世界模型闭环更新的相关路线。
- [人形 BFM 纵深 Stage 2](../../roadmap/depth-bfm.md#stage-2-跟踪主线从-deepmimic-到-hover)：从全身跟踪到多格式低层指令。

## 参考来源

- [原文 v1 归档](../../sources/papers/holomotion_2_arxiv_2611_41643.md) · [作者主页归档](../../sources/sites/holomotion-2.md) · [共享仓发布范围](../../sources/repos/holomotion-2.md)

## 推荐继续阅读

- [arXiv HTML v1](https://arxiv.org/html/2611.41643v1)：重点阅读 §3.4、§4.5、附录 B 与 D。
