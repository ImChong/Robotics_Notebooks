---
type: entity
project_id: locoman-humanoid-benchmark
tags: [paper, humanoid, loco-manipulation, benchmark, dataset, sim2real]
status: complete
updated: 2026-12-10
arxiv: "2612.01678"
project: "https://zhutengjie.github.io/LocoMan_page/"
summary: "LocoMan 用仿真全身遥操作构建 121 项 G1 移动操作任务和 14,510 条演示，分别研究能力、控制器兼容、虚实迁移与未见任务。"
original: ../../sources/papers/locoman_arxiv_2612_01678.md
sources:
  - ../../sources/papers/locoman_arxiv_2612_01678.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/sim2real-transfer-workflow.md
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./paper-locomanilab.md
---

# LocoMan：全身人形移动操作数据集与基准 / A Large-Scale Dataset and Benchmark for Whole-Body Humanoid Loco-Manipulation

## 一句话定义

LocoMan 把人类全身动作遥操作到仿真的 Unitree G1，以场景重渲染扩充视觉变化，并用一组任务分别考察移动、姿态适应、操作及上下身协同。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 用于复用和多样化视觉背景 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| WAM | World Action Model | 世界动作模型 |
| DoF | Degrees of Freedom | 机器人关节自由度 |

## 为什么重要

高层规划预测到了抬脚轨迹，不代表低层一定能跟准并跨过障碍。LocoMan 把高层策略、动作表达与底层跟踪一起纳入评测，同时保留人类参考命令与实际仿真轨迹，帮助定位失败在策略还是执行接口。

## 核心原理

- **采集：** PICO 双目虚拟视角向操作者反馈，光学动作捕捉经 SONIC 编码为 64 维运动 token。MuJoCo 以 2,000 Hz 仿真、400 Hz 记录状态；人参考、token 与训练视觉用 50 Hz 口径。机器人为修改版 29 DoF G1，带双三指手与 ZED 2i；手控制简化为开/合。
- **增强：** 用 Isaac Sim 回放交互轨迹，重渲染进 384 个任务兼容的 3DGS 场景，并改变照明、材质、相机与图像。42.37 小时是原始运动，约 200 小时是增强后的视觉序列，不是独立遥操作数据。
- **接口：** SONIC 配置的高层输入含左头部相机图像、任务指令及 46 维本体状态，输出 40 步、每步 64 维 token 加两个手部命令。ScaleBFM 改为每步 47 维：骨盆、双腕、双踝各自 3D 位置与 6D 旋转，加两个手部命令；监督也相应改变。

```mermaid
flowchart LR
  H["光学动捕与 PICO 双目反馈"] --> S["SONIC 驱动仿真 G1，记录命令和状态"]
  S --> R["Isaac Sim 回放、3DGS 混合渲染与随机化"]
  S --> D["动作监督与任务标注"]
  R --> P["微调视觉语言动作策略或世界动作模型"]
  D --> P
  P --> K["按控制器接口执行并评分"]
  K --> T["121 项仿真能力评测"]
  K --> V["四项匹配任务真机迁移"]
  K --> U["八项未见任务泛化"]
```

## 工程实践

- 先对齐[全身动作跟踪](../methods/whole-body-motion-tracking.md)的坐标系、参考表达与频率，再比较任务终分。保留脚离地时段的参考与执行轨迹，以区分高层没规划抬脚和低层没跟上。
- 按[人形移动操作任务](../tasks/loco-manipulation.md)分开报完整成功和部分进度。主仿真每任务 20 个随机配置；108 项二元成功，13 项长程任务用完成子目标比例。总体为 121 个任务等权平均，并非 121 项完整成功率。
- 做[Sim2Real](../methods/sim2real-transfer-workflow.md)时先锁定相机参数、物体物理属性及控制器版本；项目尚无可运行实现，流程图是论文级机制，不是代码运行时序。

### 源码运行时序图

官方仓库 `LocoManBench/LocoMan` 提供仿真训练与策略运行入口 `train/repo/Isaac-GR00T/gr00t/policy/server_client.py`、`eval/sync_eval_mujoco_gr00t/vendor/gr00t/policy/server_client.py` 与模块 `train/repo/Isaac-GR00T/gr00t/eval/run_gr00t_server.py`（检出类/函数 `MsgSerializer, ServerConfig, VideoConfig`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as train/repo/Isaac-GR00T/gr00t/policy/server_clien
    participant ENV as eval/sync_eval_mujoco_gr00t/vendor/gr00t/policy/
    participant POL as train/repo/Isaac-GR00T/gr00t/eval/run_gr00t_serv
    participant SIM as msgpack
    CLI->>ENV: Parse args & initialize environment via main
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via MsgSerializer and log rollout/checkpoint
```

## 数据集速查

| 维度 | 内容 |
|---|---|
| 规模 | 121 项任务、301 件物体、14,510 条轨迹；42.37 小时原始运动，超过 760 万图像帧 |
| 模态 | 仿真状态、人类参考动作、SONIC token、手部指令、第一人称视觉和任务标注 |
| 许可证 | 论文的开放许可不覆盖尚未公开的数据包；数据集许可证未核实 |
| 重定向就绪度 | 论文描述的轨迹已映射到修改版 G1；跨机器人仍需适配，当前无可下载文件验证 |

## 评测结果与对比

| 对照 | 作者报告 | 如何解读 |
|---|---|---|
| 表 3：固定 SONIC，六种高层策略 | WB-WAM 62.95；GR00T N1.7 48.88、π0.5 48.02（%） | 121 项异质计分；WB-WAM 长程子目标分 42.04，不是完整成功率 |
| 表 3–5：改用 ScaleBFM 的分层配置 | WB-WAM 62.95 → 21.32；GR00T N1.7 48.88 → 17.35（%） | 不同的目标表征、监督与低层跟踪组合；不宜外推为控制器通用排名 |
| 图 7：四项匹配任务的三种策略 | 仿真 53.75%、G1 真机 47.50% | 每策略每任务 10 次真机试验；不是全 121 项真机结论 |
| 表 6：八项未见任务 | GR00T N1.7 与 WB-WAM 的物体泛化均 40%；最佳组合泛化仅 5% | 物体组含新物体或熟悉物体的新搭配，不能当开放世界泛化 |

## 结论

适合作为 G1 全身移动操作的任务设计和分层接口评估参考。比单看总分更值得复用的是：按能力拆结果，并单独检查计划与执行跟踪误差。

## 局限与风险

- 遥操作轨迹是**人控仿真机器人**的数据；真实相机配置、资产重建与少量真机验证不把全部数据变成真机演示。
- 121 项覆盖下肢控制、上肢操作、姿态适应、全身协调、双手协调与长程执行，不表示每个类别都已达到高成功率。
- 官方项目页的代码与数据按钮仍未开放；论文许可不能推定将来配套资产的许可。

## 关联页面

- [AWKN-Mark](./paper-awkn-mark.md) — T800 Pro 阶段级诊断和实际半开源评测接口。

- [人形参考运动与操作数据集选型](../comparisons/humanoid-reference-motion-datasets.md)
- [LocoManiLab](./paper-locomanilab.md)：不同团队、不同基准，不能混用任务和实现。
- [LocoMan 四足平台（2024）](https://arxiv.org/abs/2403.18197)：同名但不是本论文的数据集。
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [arXiv v2 全文核对](../../sources/papers/locoman_arxiv_2612_01678.md)
- [作者项目页](https://zhutengjie.github.io/LocoMan_page/)

## 推荐继续阅读

- [v2 PDF：§4–5、附录 C–D](https://arxiv.org/pdf/2612.01678v2)
- [人形移动操作基准选型指南](../queries/humanoid-loco-manipulation-benchmark-selection.md)
