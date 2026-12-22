---
type: entity
project_id: zdtaichu-5-1-rua-sft
project: https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT
dataset: https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT
repository_owner: TaichuAI
tags: [dataset, robot-use-agent, manipulation, simulation, imitation-learning]
status: complete
updated: 2026-12-22
original:
  - ../../sources/datasets/zdtaichu-5-1-rua-sft.md
sources:
  - ../../sources/datasets/zdtaichu-5-1-rua-sft.md
related:
  - ./zdtaichu-5-1-4b.md
  - ./dataset-zdtaichu-5-1-rua-rl.md
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/robot-agent-harness.md
summary: "24,607 条仿真 RUA 多轮轨迹，15,000 条失败回合也有正确的中间步骤；train 标志控制哪些助手回合进入 SFT loss，而非用终局成功替代标注。"
---

# ZDTaichu5.1-RUA-SFT：回合级监督机器人使用数据 | Turn-reviewed Robot-Use Agent SFT Dataset

## 一句话定义

用于训练会看图、执行代码并读执行反馈的机器人使用智能体；按助手回合标注可监督内容，不是只保留成功轨迹的 VLA 动作数据集。

## 英文缩写速查

- RUA：Robot-Use Agent。
- SFT：Supervised Fine-Tuning，监督微调。
- TAR：归档文件；RGB：彩色图像。

## 为什么重要

终局失败不代表此前每次推理都错；15,000 条失败轨迹中有 402,301 个可监督助手回合。把成功/失败与逐轮质量解耦可以保留有用的恢复经验。

## 核心原理

| 仿真子集 | 成功 / 失败 | 总回合轨迹 |
|---|---:|---:|
| LIBERO | 3,000 / 5,000 | 8,000 |
| RoboCasa | 3,000 / 5,000 | 8,000 |
| RoboTwin | 3,000 / 5,000 | 8,000 |
| RoboDojo | 607 / 0 | 607 |
| 合计 | 9,607 / 15,000 | 24,607 |

规模为 222 TAR 分片、593,858 张 RGB 帧、612,671 个监督助手轮次。这些不是 612,671 次机器人电机动作。LIBERO 使用原始 LIBERO-130 而非 PRO，RoboCasa 来自 Pretrain300，RoboTwin 来自与评测清单分离的训练场景；RoboDojo 为 no-think 工具调用。全部公开轨迹属于 train split。

```mermaid
flowchart LR
  T["多轮任务轨迹"] --> X["观测、工具、回复、终局"]
  X --> G["逐轮 train 标签"]
  G --> M["保留历史，按标签屏蔽损失"]
  M --> U["SWIFT JSONL 与图像引用"]
  U --> S["多模态 SFT"]
```

## 工程实践

| 字段 | 含义 |
|---|---|
| trajectory_id、subset、suite、task_id、seed | 稳定轨迹和任务场景身份 |
| environment_success | 仿真终局是否成功 |
| messages[].role/content/reasoning_content | 历史消息和可空推理文本 |
| messages[].train | 只有 assistant 可取 1；1 进入监督，0 不计该轮 loss |
| image_refs、images[] | 图像占位与文件的配对 |

源码 `scripts/convert_to_swift.py` 读取 TAR、提取图像，按顺序建立图像路径，映射 assistant 的 `train` 到 `loss`；合并相邻 user/tool/observation，去掉末尾非 assistant 轮次，并丢弃没有任何正监督轮的轨迹。不要删除错误轮次再假装后面的纠正有相同上下文。先按 `metadata/index.parquet` 筛选少量轨迹，用转换器的 `--max-episodes` 做最小样本检查，再验证模板和长度。

## 局限

不是可直接用于固定 Hz 关节动作模仿的真机数据；缺少明确的低层关节/力矩轨迹重定向接口。很多带推理的长轨迹超 128K，部分超过模型 256K 上限；数据公开总数不等于实际被训练的数量。许可证 CC BY-NC 4.0，叠加原基准及生成模型使用条款；商业应用需另核许可。

## 关联页面

- [ZDTaichu5.1-4B](./zdtaichu-5-1-4b.md)
- [RUA-RL 起点数据](./dataset-zdtaichu-5-1-rua-rl.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)

## 参考来源

- [发布方数据卡、Schema、统计与转换器核对](../../sources/datasets/zdtaichu-5-1-rua-sft.md)
- [ModelScope 数据镜像](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT)

## 推荐继续阅读

先取一条失败轨迹，分别读终局状态、有效监督回合和被 mask 的轮次，再对照训练时 loss 的实际作用范围。
