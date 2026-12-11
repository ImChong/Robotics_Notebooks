---
type: entity
project_id: wasd-writing-agents-steer-dreams
arxiv: "2612.02446"
project: https://wasd-tasl.github.io/
tags: [paper, robotics, manipulation, world-model, georgia-tech, umich, utoronto]
status: complete
updated: 2026-12-03
summary: "WASD 让推理智能体改写世界动作模型的未来视频潜变量，冻结模型也能根据改写后的想象生成纠偏动作。"
original:
  - ../../sources/papers/wasd_arxiv_2612_02446.md
sources:
  - ../../sources/papers/wasd_arxiv_2612_02446.md
  - ../../sources/sites/wasd_tasl.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
---

# WASD：改写世界动作模型的想象以纠偏 / WASD: Writing Agents Steer Dreams

## 一句话定义

WASD 让推理智能体先看世界动作模型预测的未来，必要时改写几帧，再由原模型生成相应动作，而不是让智能体逐步遥控机器人。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| WASD | Writing Agents Steer Dreams | 把纠偏写入模型所预测的未来 |
| WAM | World Action Model | 联合预测未来观测与机器人动作 |
| RFM | Robotic Foundation Model | 论文比较的机器人基础模型类别 |
| RGB-D | Red, Green, Blue and Depth | 仿真中用标定画面与深度绘制纠偏帧 |

## 为什么重要

[机器人智能体执行框架](../methods/robot-agent-harness.md) 不一定要让语言模型直接挑动作。与给机器人补一句文字不同，WASD 直接修改[生成式世界模型](../methods/generative-world-models.md)内部原本用于生成动作的未来表示，让模型继续负责连续控制。它针对的是[操作](../tasks/manipulation.md)中的纠偏，不保证补上模型从未学过的接触技能。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 佐治亚理工学院、加州大学河滨分校、多伦多大学、密歇根大学安娜堡分校 |
| 预印本 | arXiv:2612.02446v1；2026-12-01 UTC 提交 |
| 验证平台 | LIBERO-Recover 仿真、Franka Research 3 单臂 |

## 核心原理

1. **先读后写。** WAM 先预测候选动作块及未来视频，不立即执行。智能体查看解码帧、当前多视角画面和夹爪状态，确认是否朝正确目标运动；可执行的方案不改。
2. **把修正写进潜空间。** 需要纠偏时，可画一段路线，或沿原计划在指定位置停止并闭合夹爪。将绘制帧用原视频编码器编码，在每轮去噪固定选定未来槽位，再由 WAM 生成动作；只改推理输入，不更新 WASD-Zero 的权重。
3. **区分同步触发与后台审查。** 开始前及检测到空抓或掉落后才同步等待智能体；后台编辑要到下一动作块边界，并以当时手位姿重新锚定。仿真用机器人几何及标定画面绘制，真机用图像编辑模型绘制。
4. **WASD-Tune 增加后训练和任务门控。** 训练混合为原始 LIBERO 示范 50%、成功引导轨迹 35%、智能体生成技能轨迹 15%。后训练后，在校准划分按任务固定是否启用引导，避免干扰原本能完成的技能。

```mermaid
flowchart TD
  O["当前画面、指令和夹爪状态"] --> W["WAM 提议动作与未来视频"]
  W --> J{"智能体判断候选未来"}
  J -->|保留| A["执行原动作块"]
  J -->|纠偏| E["绘制路线或停止闭合"]
  E --> Z["视频编码；去噪时固定未来潜变量槽位"]
  Z --> B["WAM 生成并执行纠偏动作块"]
  A --> O
  B --> O
```

## 工程实践与评测

| 对照 | 作者报告 | 比较口径 |
|---|---:|---|
| OpenWAM → WASD-Zero | 52.2% → 67.0% | LIBERO-Recover 全集，冻结同一基座 |
| Cosmos → WASD-Zero | 42.7% → 61.4% | 同基准；通过适配器调整帧布局和块长度 |
| 朴素后训练 → WASD-Tune | 50.1% → 71.8% | 全集；门控校准之外另报告 68.6% → 71.6%（仅后训练对带门控） |
| 真机 OpenWAM → WASD-Zero | 9/60 → 48/60 | Franka Research 3，三项任务，每项每方法 20 次；两组共用在该平台适配过的权重 |

相同纠偏若只写成单块语言指令，配对消融比潜变量编辑低 15.3 个百分点；去掉同步等待低 13.7 个百分点。表 2 的 token 比较使用共享划分，每回合中位 30.2k；对比 Harness 的 1.30M 是 token 比例，不是端到端实时性。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.02446 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 与其他工作对比

- [X-Harness](./paper-x-harness.md) 通过闭环代码组织冻结策略、感知工具和动作原语；WASD 通过未来潜变量改变模型发出的动作，不是替换编排层。不同论文中的 Harness 对照不能等同。

## 局限与风险

- 要能读取、改写视频分支的未来潜变量；只有黑盒动作 API 时，不能直接套用。长时推理仍会在同步点暂停，不能视为无阻塞控制。
- 表 1 的 Tune 总分含门控校准划分，迁移至新任务或平台时应看独立测试。真机仅一个平台和三种纠偏任务，且底层策略用平台示范适配；并非零样本硬件部署。
- **源码运行时序图：不适用。** 官方站点的 Code 按钮指向站点仓库，未核实有可运行 WASD 实现、训练权重或轨迹数据。上图为论文方法，而非仓库调用链。

## 结论

若难点是错目标或漏抓后的纠偏，改写未来表示可以保留底层动作模型的速度与技能；若难点是执行新接触技能，还需要数据或后训练。

- 固定同一底层检查点，分别比较不引导、文字引导、潜变量引导。
- 将失败前后暂停次数、等待时间和恢复成功率分开统计。
- 在留出划分判断哪些任务不需要引导，避免破坏原先可靠的动作。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) · [机器人智能体执行框架](../methods/robot-agent-harness.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文全文与评测口径](../../sources/papers/wasd_arxiv_2612_02446.md)
- [官方项目页与开放状态](../../sources/sites/wasd_tasl.md)

## 推荐继续阅读

- [WASD 论文全文](https://arxiv.org/html/2612.02446v1)
