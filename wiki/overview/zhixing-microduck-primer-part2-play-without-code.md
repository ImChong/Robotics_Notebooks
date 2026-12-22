---
type: overview
tags: [microduck, mjlab, tutorial, wechat-curator, deployment-rehearsal, keyboard-teleop]
status: complete
updated: 2026-12-22
related:
  - ./zhixing-microduck-primer-album-technology-map.md
  - ./zhixing-microduck-primer-part1-zero-hardware-start.md
  - ./zhixing-microduck-primer-part3a-cloud-gpu-ppo-training.md
  - ../entities/pollen-microduck-rl.md
  - ../entities/mjlab.md
original:
  - ../../sources/repos/microduck_rl.md
sources:
  - ../../sources/repos/microduck_rl.md
  - ../../sources/blogs/wechat_zhixing_microduck_primer_part2_play_no_code_2026-10-02.md
summary: "用 play 看训练检查点，用 infer_policy.py 在 CPU 仿真中核对 ONNX 的 61 维观测与 14 维动作。"
---

# 具身智能入门② · 不写代码把 Microduck「玩」明白

## 一句话定义

在 **CPU 仿真** 里用官方脚本驱动已导出 ONNX，把 **命令槽 → 观测 → 动作** 的数据流玩熟，再谈改奖励或上真机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MDP | Markov Decision Process | 观测/奖励/终止在 `mdp.py` 集中 |
| BAM | Better Actuator Models | 默认电压舵机仿真；`--no-bam` 为对照 |
| DR | Domain Randomization | 训练随机化；玩预训策略时不改 |
| CPU | Central Processing Unit | `infer_policy` 可在 CPU MuJoCo 彩排 |
| GPU | Graphics Processing Unit | `play` / `train` 走 MuJoCo Warp |

## 为什么重要

- **部署彩排** 与 **训练查看器** 分离：`infer_policy.py` 更贴近 Runtime 命令语义。
- 切换行走、坐立或翻滚时，分别核对各模型接受的命令布局。

## 核心原理

```mermaid
flowchart LR
  KB[键盘 / twist 命令] --> CMD[13D 命令槽零填充]
  SENS[状态与动作历史 48D] --> OBS[61D 观测]
  CMD --> OBS
  OBS --> ONNX[ONNX actor]
  ONNX --> ACT[14D 动作，经缩放得到目标]
```

## 工程实践

| 目标 | 命令 |
|------|------|
| 看 GPU 训练结果 | `uv run play Mjlab-Velocity-Flat-MicroDuck --wandb-run-path …` |
| 键盘彩排 ONNX | `uv run scripts/infer_policy.py --walking output.onnx --new-cmd-obs` |
| 多策略切换 | 追加 `--standing`、`--sitstand`、`--roulade` 等 |

先看启动日志中的 `Observation size`。本例的 14 关节模型有 48 维状态和历史动作。若日志显示 51，先查是否少传了 `--new-cmd-obs`，旧模式只拼接 3 个速度量。切换后应为 48 + 13 = 61，再与 ONNX 输入形状核对。

## 局限与风险

- `play` 回放检查点。它能走，只说明训练侧可用，导出后的归一化仍要用 ONNX 验证。
- `--sitstand` 还需给出坐立模型路径，缺少新命令开关时脚本会在参数检查阶段退出。

## 关联页面

- [③上 云 GPU 训练](./zhixing-microduck-primer-part3a-cloud-gpu-ppo-training.md)
- [mjlab 实体](../entities/mjlab.md)

## 参考来源

以下以官方版本 `29fe1f1a` 为准，专辑用于定位主题。本页为静态核对，未运行训练或真机。见[Microduck 训练与机载仓、导出及推理源码核对记录](../../sources/repos/microduck_rl.md)

- [wechat_zhixing_microduck_primer_part2_play_no_code_2026-10-02.md](../../sources/blogs/wechat_zhixing_microduck_primer_part2_play_no_code_2026-10-02.md)

## 推荐继续阅读

- [microduck_rl infer_policy 源码](https://github.com/pollen-robotics/microduck_rl/blob/develop/scripts/infer_policy.py)
