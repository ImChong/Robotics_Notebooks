---
type: overview
tags: [microduck, onnx, ppo, wandb, tutorial, wechat-curator, export]
status: complete
updated: 2026-12-22
related:
  - ./zhixing-microduck-primer-part3a-cloud-gpu-ppo-training.md
  - ./zhixing-microduck-primer-part4-rust-runtime-onnx.md
  - ../entities/pollen-microduck-rl.md
  - ../concepts/reward-design.md
original:
  - ../../sources/repos/microduck_rl.md
sources:
  - ../../sources/repos/microduck_rl.md
  - ../../sources/blogs/wechat_zhixing_microduck_primer_part3b_ppo_logs_onnx_2026-10-02.md
summary: "核对 PPO 分项奖励和课程边界，导出带观测归一化的 ONNX，并正确解释 CSV 里的动作时间。"
---

# 具身智能入门③（下）· 读懂 PPO 产出与 ONNX 导出

## 一句话定义

训练结束后用 **wandb 日志** 判断策略是否在学主任务，再用 **`scripts/export.py`** 导出标准行走策略的 `[1,61]→[1,14]` ONNX。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ONNX | Open Neural Network Exchange | 部署策略格式 |
| PPO | Proximal Policy Optimization | Episode 级奖励日志解读对象 |
| wandb | Weights & Biases | 默认实验跟踪 |
| CSV | Comma-Separated Values | `infer_policy --save-csv` 对齐 Rust 用 |
| xvfb | X virtual framebuffer | 无头 GPU 机跑 infer 常用 |

## 为什么重要

- 只导出网络权重可能漏掉观测归一化，训练端回放无法发现这个差异。
- 单看总回报可能掩盖主任务退化，应分别检查跟踪奖励和已加权的惩罚。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["wandb 训练日志"]
    N1["奖励与课程核对"]
    N2["checkpoint"]
    N3["scripts/export.py"]
    N4["含归一化 ONNX"]
    N5["infer_policy.py"]
    N6["观测与动作 CSV"]
    N7["Rust 对齐检查"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N7 --> N3
```

## 核心原理

`scripts/export.py` 调用 `mjlab_microduck.export`。在 `run_export` 中，运行器读入检查点，调用 `export_policy_to_onnx`，把观测归一化层随前馈网络一起写入图中。

## 工程实践

```bash
# 将 model_199.pt 换成本次训练生成的实际路径
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --checkpoint-file ./model_199.pt
xvfb-run -a uv run scripts/infer_policy.py --walking output.onnx --new-cmd-obs --save-csv obs.csv
```

### 日志检查清单

- 主任务 reward 项随迭代 **实质上升**（非仅正则项抬总 reward）。
- 若换阶段后指标骤降，先固定课程难度重测，隔离任务变化的影响。
- 惩罚项加权值 **不应为正**。

## 局限与风险

- `get_observations()` 在推理前读取上一步动作，推理后 `last_action` 已被覆盖。写 CSV 时又取了一次观测，所以该行的 `obs_34` 至 `obs_47` 已是本步动作。复核同一连续片段的输入时，用前一行的动作还原这 14 个数，遇到重置需单独处理。
- 有记录时，退出循环后才写盘。脚本捕获 Ctrl+C，强制结束进程可能丢失尚在内存中的数据。

## 关联页面

- [④ Rust 运行时](./zhixing-microduck-primer-part4-rust-runtime-onnx.md)
- [Reward Design](../concepts/reward-design.md)

## 参考来源

以下以官方版本 `29fe1f1a` 为准，专辑用于定位主题。本页为静态核对，未运行训练或真机。见[Microduck 训练与机载仓、导出及推理源码核对记录](../../sources/repos/microduck_rl.md)

- [wechat_zhixing_microduck_primer_part3b_ppo_logs_onnx_2026-10-02.md](../../sources/blogs/wechat_zhixing_microduck_primer_part3b_ppo_logs_onnx_2026-10-02.md)

## 推荐继续阅读

- [microduck_rl AGENTS.md — Training ops](https://github.com/pollen-robotics/microduck_rl/blob/develop/AGENTS.md#training-ops--reading-a-run)
