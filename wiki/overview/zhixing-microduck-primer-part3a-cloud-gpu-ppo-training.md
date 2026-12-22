---
type: overview
tags: [microduck, ppo, mjlab, cloud-gpu, tutorial, wechat-curator, uv]
status: complete
updated: 2026-12-22
related:
  - ./zhixing-microduck-primer-part3b-ppo-logs-onnx-export.md
  - ./zhixing-microduck-primer-part2-play-without-code.md
  - ../entities/pollen-microduck-rl.md
  - ../methods/ppo.md
  - ../concepts/domain-randomization.md
original:
  - ../../sources/repos/microduck_rl.md
sources:
  - ../../sources/repos/microduck_rl.md
  - ../../sources/blogs/wechat_zhixing_microduck_primer_part3a_cloud_gpu_ppo_2026-10-02.md
summary: "用 64 个并行环境和 5 次迭代先验证 Microduck 行走任务，再按可用显存扩展 PPO 训练。"
---

# 具身智能入门③（上）· 云 GPU 跑通 PPO 训练

## 一句话定义

在 **云端 CUDA 实例**克隆 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)，用 **smoke → 长跑** 两阶段跑通主行走任务 PPO。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PPO | Proximal Policy Optimization | rsl_rl on-policy 训练 |
| CUDA | Compute Unified Device Architecture | MuJoCo Warp 训练必需 |
| HF Jobs | Hugging Face Jobs | 无云 GPU 时的 `--hf-jobs` 备选 |
| env | parallel environments | 4096 并行为 README 推荐量级 |
| uv | Astral uv | 官方包管理与 `uv run` 入口 |

## 为什么重要

- 把 **环境错误** 压在 smoke（64 env × 5 iter）阶段，避免云端长跑空烧。
- 与 [BAM](../entities/paper-bam-extended-friction-servo-actuators.md)与域随机化（DR）有关的配置先保持默认，便于定位错误。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["云端 CUDA 环境"]
    N1["uv sync"]
    N2["64 env smoke"]
    N3["环境与配置检查"]
    N4["4096 env 长跑"]
    N5["mjlab 与 BAM 仿真"]
    N6["PPO 更新"]
    N7["wandb 与 checkpoint"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N3 --> N1
    N4 --> N5
    N5 --> N6
    N6 --> N5
    N6 --> N7
```

## 核心原理

训练环：`mjlab` Warp 仿真 → PPO 50 Hz 决策 → BAM XL330 电压律 + DR → rsl_rl 更新；日志进 wandb 项目 `mjlab_microduck`。

## 工程实践

```bash
git clone https://github.com/pollen-robotics/microduck_rl && cd microduck_rl
git checkout 29fe1f1a50ba2f05f196c3979da8b42622413d21
uv sync
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096
```

先单独执行 64 环境的命令，确认行走策略接收 61 维观测、环境可步进、更新没有出现 NaN。通过后再按显存调整最后一条命令中的环境数。保存任务名、提交号和检查点路径，供导出时复用。

## 局限与风险

- 五轮更新只能发现配置和数值问题，不能据此判定策略已学会行走。
- 4096 是示例并行数。云实例释放前要另存模型和配置，训练仓也提供远程 GPU 作业入口。

## 关联页面

- [③下 日志与 ONNX](./zhixing-microduck-primer-part3b-ppo-logs-onnx-export.md)
- [PPO 方法页](../methods/ppo.md)

## 参考来源

以下以官方版本 `29fe1f1a` 为准，专辑用于定位主题。本页为静态核对，未运行训练或真机。见[Microduck 训练与机载仓、导出及推理源码核对记录](../../sources/repos/microduck_rl.md)

- [wechat_zhixing_microduck_primer_part3a_cloud_gpu_ppo_2026-10-02.md](../../sources/blogs/wechat_zhixing_microduck_primer_part3a_cloud_gpu_ppo_2026-10-02.md)

## 推荐继续阅读

- [microduck_rl Quickstart](https://github.com/pollen-robotics/microduck_rl#quickstart)
