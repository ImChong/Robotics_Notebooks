---
type: entity
project_id: eta0
tags: [paper, robot-use-agent, embodied-agent, agentic-sft, manipulation, shanghai-innovation-institute, fudan]
status: complete
updated: 2027-01-02
arxiv: "2612.40976"
project: https://openmoss.ai/OpenETA/
weights: https://huggingface.co/OpenMOSS-Team/ETA0-27B
dataset: https://huggingface.co/datasets/OpenMOSS-Team/ETA0-PostTraining-Data
code: https://github.com/OpenMOSS/OpenETA
code_scope: main / eta0/ request harness and ETA0-27B model post-training report
project_distinction: "独立论文 arXiv:2612.40976，研究训练后 η₀ 模型；同仓库的 arXiv:2608.03924 为原始 ETA 范式及旧 MCP harness。"
repository_owner: OpenMOSS
original: ../../sources/papers/eta0_arxiv_2612_40976.md
sources:
  - ../../sources/papers/eta0_arxiv_2612_40976.md
  - ../../sources/repos/eta0.md
  - ../../sources/sites/eta0.md
related:
  - ./paper-eta-rl.md
  - ./paper-agentic-2608-03924.md
  - ./paper-pear-robot-use-rl.md
  - ./libero-benchmark.md
  - ./robocasa.md
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
summary: "基于 Qwen3.8-27B 两阶段离线 SFT，以统一视觉查询及末端运动命令闭环控制机器人；LIBERO 38任务2083成功轨迹能迁移其他仿真和有限真机任务。"
authors:
  - "Yifei Zhang"
  - "Zezheng Huai"
  - "Jinhao Wu"
  - "Yitong Chen"
  - "Yubang Wang"
  - "Yang Wang"
  - "Changyi Li"
  - "Yuhao Xu"
  - "Haocheng Xu"
  - "Jiahao Lu"
  - "Shicheng Fang"
  - "Sixian Li"
  - "Haozhe Zhang"
  - "Xuyang Ge"
  - "Lei Xiao"
  - "Pengfang Qian"
  - "Qiming Fan"
  - "Yikang Zhou"
  - "Jingjing Gong"
  - "Yang Gao"
  - "Jing Huo"
  - "Jie Tang"
  - "Hechang Chen"
  - "Yuxin Wang"
  - "Kai Lv"
  - "Xipeng Qiu"
---

# η₀ / ETA0：从模拟交互学习机器人使用能力

> 署名核对（2027-01-02）：[arXiv:2612.40976v1 作者元数据](https://arxiv.org/abs/2612.40976v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

η₀ 不是从视觉一次性回归关节动作的策略，而是通过 OpenETA 工具读取局部深度、组织动作、读取执行反馈和自主重规划的 27B 文本命令生成模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ETA | Embodied Task Agent | 基于工具的具身任务智能体 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| CoT | Chain of Thought | 教师推理序列 |
| TCP | Tool Center Point | 实测工具中心点 |
| IK | Inverse Kinematics | 逆运动学 |

## 为什么重要

同一模型权重通过相同命令协议连接仿真器与不同机器人。观察失败后修正，比直接复制示范动作更接近实际任务，但有效性仍受模型已有技能、接口健壮性、几何标定和控制层安全约束影响。本篇 2026-12-24 技术报告与 [ETA 原始范式](paper-agentic-2608-03924.md) 不同：后者描述运行时框架，本篇明确训练模型及对照评测，复用仓库但不复用论文节点。

## 核心原理

- Stage1：3,924,369 视觉/真实与仿真机器人例子、17数据源，按 token 平衡 5类监督（native command/sim/EEF/plan/grounding分别30/30/25/10/5%）。128 H200、6000步。
- Stage2：以 Kimi K3.1 Pro 在 LIBERO 38个任务中的2,083成功 episode 训练；保留 episode 中失败抓取及恢复反馈，切分2,279 fragments / 55,076 turns，双 pass 2,279更新、16 H200。Stage2-only 跳过Stage1。
- Qwen3.8-27B Base VLM 结构不变，联合监督 CoT/JSON命令 next-token；非 VLA 独立动作头。mark_point 单像素回投影、bbox 区域深度、move_to 相对当前实测 TCP（mm、轴角degrees）、motion_traj 绝对轨迹、finish 仅结束。每仿真运动段1–60 tick、20Hz，不是模型生成频率。
- 主协议默认单独 S1 + minimal interface；可选 S2 消除目标模糊/困难部位抓取，S0 在执行前检查几何可达与碰撞。附录四块记忆（固定 prefix、阶段摘要、活跃历史、实时观察），K=24 控制阶段压缩；不把静态视觉提示一直塞入输入。

## 流程总览

```mermaid
flowchart TD
  A["目标、相机和实测状态"] --> B["ETA0 生成 JSON 命令"]
  B --> C{"OpenETA 校验观测ID和命令"}
  C -->|查询| D["mark_point 或 bbox"]
  C -->|移动| E["可选 S0 检查，控制器执行"]
  C -->|拒绝| F["结构化错误"]
  C -->|finish| G["原生评测判定"]
  D --> B
  E --> H["新观察和执行反馈"]
  H --> B
  F --> B
  I["可选 S2 精炼任务提示"] --> B
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant C as deploy/run_libero.py
  participant R as eta0/run.py
  participant H as eta0/harness.py
  participant B as Benchmark adapter
  participant P as Policy client
  C->>R: scripts/eta0_run.py 入口
  R->>H: run 或 run_request
  loop Episode
    H->>B: observe
    H->>P: RGB和TCP overlay及历史
    P-->>H: 结构化命令
    alt visual query
      H->>H: visual_query 返回测量 零物理步
    else motion
      H->>B: validate_action
      H->>B: execute exactly once
      B-->>H: 实测反馈
    end
    H->>B: success 原生判据
  end
  H-->>R: events和RESULT.json
```

固定 main 81144b4 的本地 offline fixture 执行两段请求，首次动作预算耗尽，后续 native_success；未运行真实模型或仿真。生产部署另需有效 model endpoint、安全限位和硬件监督。

## 评测与结果

| 模型 | LIBERO 400 | LIBERO-Pro 1000 | RoboCasa 240 |
|---|---:|---:|---:|
| Base |18.0%|17.2%|25.0%|
| Stage1 |68.3%|64.3%|35.0%|
| Stage2-only |85.5%|79.9%|50.4%|
| Full |88.5%|82.0%|53.3%|

- 主结果论文表3，Qwen各检查点统一OpenETA，1h wall-clock、2×H200 BF16 TP2 vLLM+DFlash2；Kimi teacher 不同上限（12h/40 motion），VLA leaderboard 每variant50次、本方法5次。Stage1有617条LIBERO-Pro记录，不能视作完全无基准曝光。Pro-10仍仅51.6%，174/180失败超时、6/180压缩失败。
- Franka 三相机、Robotiq2F、未再微调，block10/10+food10/10+sorting4/5+扰动5/5=29/30。Stage2-only 扰动也5/5；full 首次横移目标较高5/5，only 2/5，不证明安全；Piper 新双臂示范1个成功做菜流程，约880秒，其他衣物/抽屉/套筒/插入失败。插花/写字为独立单例展示。
- 同613个成功Pro初态 Stage1→full 13.83→5.98分钟，tokens95470→19620，仍非低延迟连续控制。Base真机75.1%命令被拒，η₀4.2%；收益同时可能来自协议格式学习与闭环技能。
- 附录早期XML与JSON消融：S2 对对象歧义和部位抓取短文字有益、静态标记图可能退化；S0 rejection 降低非桌面接触13→5/72场景（检查47ms、重规划19秒），不是实机安全验证；K24N 两种子 native72/80。冻结模型 RoboLab 跨session notes重复任务15→23/100、held-out仅1/60，需避免把记忆收益当通用自进化。
## 与其他训练及评测设置对比

在统一的 OpenETA 接口上，用 Base、Stage1、Stage2-only 和 Full 对照不同训练阶段，分别查看任务完成、命令拒绝和用时。与 Kimi 教师或 VLA 榜单比较时，应先对齐执行预算和每种变体的评测次数。

## 工程实践

- Apache-2.0代码及BF16 checkpoint；HF主权重55.58GB（18 shards加MTP），数据55.48GB、27,011 fragments（7历史配方），只发布仿真部分，来源许可逐项核对。单5090 NVFP4是1204 XML preview而非论文主 JSON BF16；8GB RTX3070不宜直接部署。HF 模型卡不同统计结果另见归档。

## 局限与风险

作者未做完整真实场景泛化、不同训练接口匹配数据公平比较，闭环策略也无法保障硬实时或安全。S0为可选约束，不是取消底层保护的理由。主训练 LIBERO 同分布；RoboCasa和物理扰动仅有限范围迁移。独立复现需要环境、模型、计算、训练未公开真机/通用数据和适配器，不能因权重开放认定完整重训可复现。

## 结论

少量仿真教师交互 SFT 能显著提高模型使用机器人接口的能力，迁移与执行效率必须以同条件证据分别验收。

- 先用同一接口与同初态比较 Base/Stage1/Stage2-only；把动作成功与命令格式校验分开。
- 比较相同成功样本的动作次数、模型调用和时间，不能只统计各自成功群体。
- 目标歧义才引入简明文字协助；安全预检、底层限幅及独立验证不可交给模型自报。
- 在真实扰动与未见任务测试重规划，明确独立样本数、失败种类和长时程上限。

## 关联页面

- [ETA 原始范式](paper-agentic-2608-03924.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md) · [Agentic Manipulation](../methods/agentic-manipulation-policies.md)
- [PEAR](paper-pear-robot-use-rl.md) · [LIBERO](libero-benchmark.md) · [RoboCasa](robocasa.md)

## 参考来源

- [论文全文核读](../../sources/papers/eta0_arxiv_2612_40976.md)
- [官方源码与HF资产核查](../../sources/repos/eta0.md)
- [官方项目页](../../sources/sites/eta0.md)

## 推荐继续阅读

- [论文 v1](https://arxiv.org/abs/2612.40976v1)
- [OpenETA](https://github.com/OpenMOSS/OpenETA)
- [模型](https://huggingface.co/OpenMOSS-Team/ETA0-27B) · [数据](https://huggingface.co/datasets/OpenMOSS-Team/ETA0-PostTraining-Data)

- 后续独立 RLVR 工作：[η₀-RL](./paper-eta-rl.md)，不同于本篇离线 SFT。
