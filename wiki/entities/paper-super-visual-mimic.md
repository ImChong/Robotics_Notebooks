---
type: entity
project_id: super-visual-mimic
arxiv: "2612.23596"
project: https://supervisualmimic.github.io/
code: https://github.com/SuperVisualMimic/SuperVisualMimic
repository_owner: SuperVisualMimic
tags: [paper, humanoid, parkour, whole-body-control, differentiable-world-model]
status: complete
updated: 2026-12-17
original:
  - ../../sources/papers/super-visual-mimic-paper.md
sources:
  - ../../sources/papers/super-visual-mimic-paper.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-supermimic.md
summary: "Super Visual Mimic 联合训练视觉策略和特权跟踪器，用地形感知可微世界模型及共享运动解码器学习人形跑酷。"
---

# Super Visual Mimic：数小时内训练视觉人形控制器 | Learning Perceptive Humanoid Control in Hours

## 一句话定义

用同一个可微世界模型与运动解码器，联合训练看参考动作的特权跟踪器和看深度图的视觉策略。运行视觉策略时只需要深度、本体状态历史与方向指令，不需要实时的参考动作生成器。

## 英文缩写速查

- **PHP**（Perceptive Humanoid Parkour）：作者比较的方法，亦提供参考动作来源。
- **DAgger**（Dataset Aggregation）：先训练教师、再以学生访问的状态收集监督的对照。
- **Sim2Sim**（Simulation to Simulation）：不同仿真器之间迁移，不是真机验证。

## 为什么重要

跳跃、攀爬或起身时，墙边与脚下同时可能发生接触。只在骨盆投影周围采高度图，无法同样清楚地表达身体各部位到竖直面的距离。论文把这些几何信号用于训练动力学，但不要求部署时直接读到仿真的特权地形信息。

## 核心机制

在 G1 碰撞球与胶囊上布置 48 个探针，以有符号距离和表面法向描述附近地形。该特征供世界模型与特权评价器使用，从预测状态和已知几何重算，而不是让模型预测探针值。仿真中两种策略各采一半样本，世界模型用这些轨迹拟合动力学；随后在想象轨迹中优化两套编码器及共享解码器，并对齐潜变量。深度每步重渲染，但对渲染器停止梯度；策略梯度仍通过学到的动力学。

```mermaid
flowchart LR
    A["参考动作、地形与并行仿真"] --> B["视觉策略及特权跟踪器采集"]
    B --> C["共享缓存及动力学拟合"]
    C --> D["地形探针与想象轨迹"]
    D --> E["逐步渲染深度，不反传渲染器"]
    D --> F["动力学梯度"]
    E --> G["潜变量对齐与共享运动解码"]
    F --> G
    G --> B
```

## 实验与评测

- 官方仓库列出 **Parkour16 6.9 小时**（90,000 次迭代）及 **PHP5 1.6 小时**（20,000 次），均是单张 RTX PRO 6000 Blackwell 96 GB、4,096 并行环境、每配置三次测到指定检查点的平均值。论文图 5 的 7.6 GPU 小时、166.7/185 是另一处学习曲线读数，不与 6.9 小时强行对齐。
- 论文 §4.2：在 PHP 动作评测中，本文用 1.3–1.6 GPU 小时完成 40/40，匹配 PHP 已发布策略。约 41 GPU 小时是作者用公开 mjlab 移植版复现教师与学生训练的成本，并非 PHP 原论文硬件耗时；该复现约完成 27 次。
- 表 2：同一导出的最佳种子策略，MuJoCo Warp 训练侧 173/185；跨到 MuJoCo C、Genesis、Isaac Sim 后三次平均成功数分别为 165.7、157.3、138.3（各 185 项）。附录表 16 另比较原生深度相机。三种迁移都是仿真，官方仓明确真机结果待发布。

## 与其他工作对比

[SuperMimic](paper-supermimic.md) 提供基于可微世界模型的运动模仿框架；Super Visual Mimic 增加视觉编码、地形探针与双分支并行优化。与先训教师再用 DAgger/PPO 蒸馏不同，这里的联合训练仍用参考和特权信息，但不依赖事先收敛的独立教师。

## 工程实践

先对齐数据与接口：官方 Parkour16 档案含 1,322 条训练与 296 条留出参考，PHP5 含 266／30 条；单条参考是 50 Hz 的 G1 29 关节加根状态、地形箱体与方向指令。论文控制 50 Hz、物理步长 5 ms；视觉深度输入 58×87，附录跨仿真对照启用 3–4 个控制步延迟。内存较小的官方减配仅说明 24–32 GB 档要减并行和批次，**不能把结果外推到 8 GB RTX 3070**。

### 源码运行时序

核对固定快照的 `cli.py`、`scripts/train.py`、`runners/runner.py`、`learners/wm_learner.py` 和 `learners/policy_learner.py`：

```mermaid
sequenceDiagram
    participant T as svm train 与训练入口
    participant R as SuperVisualMimicRunner
    participant S as mjlab 仿真与回放缓存
    participant W as WorldModelLearner
    participant P as PolicyLearner
    T->>R: 构建任务与配方后调用 run
    loop 训练迭代
        R->>S: 两类策略步进并保存转换
        S-->>R: 返回已采样序列
        R->>W: update 拟合世界模型
        R->>P: update 在想象轨迹中联合优化两套策略
        R->>R: 按间隔保存快照
    end
```

## 局限

跨仿真器课程成功数下降，不能替代跨真实相机、接触和电机的验证。官方数据说明提供参考动作下载及训练入口，不分发可直接用于这套训练管线的预训策略；浏览器演示与仓里的硬件适配文件均不算真机证明。此次未运行训练或下载数据档案。

## 结论

复现时应分别复查单卡时间、留出课程通过率及跨引擎跌幅。最重要的设计是用可微动力学训练共享解码器，同时让上线策略只看机载可观测量。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [楼梯与障碍地形](../tasks/stair-obstacle-perceptive-locomotion.md)
- [SuperMimic](paper-supermimic.md)
- [感知运动纵深](../../roadmap/depth-perceptive-locomotion.md)

## 参考来源

- [arXiv:2612.23596v1](https://arxiv.org/abs/2612.23596v1)；arXiv 署名机构为耶鲁、MIT、UC San Diego，作者项目页另外展示普林斯顿和悉尼大学机构标识。
- [官方论文 PDF](https://supervisualmimic.github.io/SuperVisualMimic.pdf) · [作者项目页](https://supervisualmimic.github.io/) · [固定源码](https://github.com/SuperVisualMimic/SuperVisualMimic/tree/42daf89e35883aa81397f41116cc6ec3c31d7d61) · [来源归档](../../sources/papers/super-visual-mimic-paper.md)。

## 推荐继续阅读

先读图 2、§3.2–3.3，弄清特权数据与深度梯度两条边界；接着读表 1–2 和附录 C.8，按单障碍与连续课程对比。
