---
type: entity
tags: [vla, robot-learning, spirit-ai, embodied-data, manipulation, loco-manipulation]
institutions: [spirit-ai]
status: complete
updated: 2026-12-08
project_id: spirit-v1-8
project: https://www.spirit-ai.com/en/research/spirit-v1-8
code: https://github.com/Spirit-AI-Tech/spirit-v1.8
summary: "千寻智能 Spirit v1.8 以数据质量、跨本体覆盖和训练采样配比改善动作预测的缩放曲线，公开 Moz1 基础与 Franka 微调检查点和推理、微调代码。"
original:
  - ../../sources/blogs/spirit_ai_spirit_v1_8.md
sources:
  - ../../sources/blogs/spirit_ai_spirit_v1_8.md
related:
  - ./spirit-ai.md
  - ./cn-os-spirit-v1-5.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/loco-manipulation.md
---

# Spirit v1.8: Improve the Curve Before Scaling the Data · 千寻智能 Spirit v1.8：先改善缩放曲线，再扩大数据量

## 一句话定义

Spirit v1.8 是千寻智能的视觉语言动作模型（VLA）。团队把每增加一批训练数据带来的动作预测收益作为优化目标，并在 Moz1 和 Franka 上分别报告真机结果。它与前代 Spirit v1.5 分开归档。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLA | Vision–Language–Action | 结合视觉、语言和机器人状态输出动作 |
| UMI | Universal Manipulation Interface | 不依赖目标机器人的操作示范采集接口 |
| DROID | Distributed Robot Interaction Dataset | 官方 Franka 示例复用其机器人环境接口 |
| FSDP | Fully Sharded Data Parallel | 微调代码提供的分片训练方式之一 |

## 为什么重要

采集更多时长并不等于覆盖更多技能。若数据反复出现同样的场景、物体和动作，训练误差可能只在熟悉样本上改善。Spirit v1.8 的做法是先从评测里找覆盖缺口，再决定补什么数据、如何采样，最后分别检查离线误差和真机成功率。

## 核心原理与方法

- **质量：** 高精度采集、跨本体坐标与动作对齐、自动质检，目标是让同一操作技能在不同来源的示范里有一致的监督。
- **覆盖：** 融合多模态理解与具身推理数据、uDAS 无本体操作轨迹，以及 Moz1 和其他机器人遥操作。根据视频、语言及动作分布区分重复样本与稀缺组合。
- **配比：** 用标签分布与轨迹相似度初始化比例，以轻量代理模型的验证误差筛选配比，再用各数据源梯度方向的相容性辅助调整。评测发现的薄弱项回流到下一轮采集。

```mermaid
flowchart LR
  A["理解与推理、uDAS、机器人遥操作"] --> B["对齐、质检、分析数据覆盖"]
  B --> C["按覆盖设初始配比；代理训练筛选"]
  C --> D["预训练与本体适配"]
  D --> E["分别评测预测误差和真机操作"]
  E -->|按薄弱项补采| B
```

## 评测与对比

| 实验 | 官方结果及其适用范围 |
|---|---|
| 动作预测缩放 | 模型规模相近时，v1.8 用 500 小时比 v1.5 用 5,000 小时的预测误差更低；拟合指数绝对值 0.0278 → 0.0347。不是成功率提升十倍；220 万小时是拟合外推，不是实测。 |
| Moz1 未见情境 | 各模型用同量遥操作数据先适配 Moz1，再测 66 情境、194 指令、每指令 5 次。v1.8 40.4%，Xiaomi-Robotics-1 16.0%，π0.5 12.0%。零样本指任务情境，不指未适配本体。 |
| Moz1 少样本 | 每任务类别 20 条示范；31 情境、94 测试用例。三者依次为 62.2%、39.2%、27.5%。这是独立设置。 |
| Franka | 17 项分布内、7 项分布外；24 项总体 66.2%，分布外 52.9%。官方提供 Franka 微调检查点，不是 Moz1 权重直接上机。 |
| 家庭长程展示 | 同一模型在六类家务上联合微调，每任务 100 条示范。演示包括取饮料、清洁等，不能与上表的受控成功率混算。 |

## 源码运行时序图

以 [官方源码固定提交](https://github.com/Spirit-AI-Tech/spirit-v1.8/tree/7eeaa12cba5a5c376ddd3fcf52fddec3b88709ce) 为准。Franka 示例每动作读观测，但仅在动作块耗尽时同步请求新块。服务端默认截取前 16 步，客户端目标频率默认 15 Hz；远端推理计入周期，不保证持续达到该频率。

```mermaid
sequenceDiagram
  participant D as DROID RobotEnv
  participant C as Franka client
  participant S as GPU WebSocket server
  participant P as SpiritExecutor
  loop 客户端解除暂停后
    C->>D: 读取相机和机器人状态
    alt 动作块用完
      C->>S: msgpack 观测及任务
      S->>S: FrankaProcessor 转换相机和位姿
      S->>P: infer 与 select_action
      P-->>S: 反归一化的模型动作块
      S-->>C: 转回控制坐标，截取前缀
    end
    C->>D: env.step 执行下一动作
  end
```

## 工程实践

两个公开 Hugging Face 条目都列出 `config.json`、`model.safetensors` 和 `assets/`，元数据标注 Apache-2.0 且不需申请；代码为 MIT。微调需要自行准备格式、状态 / 动作约定和相机键匹配的 LeRobot v2.1 数据。本地验证了 NumPy 数组的 msgpack 往返及相关 Python 文件语法，没有下载大权重、执行模型推理或操作机器人。Franka 另有离线 NPZ 回放入口，但仍需要策略服务器。

## 局限

官方代码与模型开放不等于完整预训练语料、评测原始日志及数据闭环系统均已公开。离线预测误差也不能直接换算为真机成功率；家庭演示、同本体未见任务评测及 Franka 迁移要按各自设置解读。官网原文是技术文章，本次未查到独立论文。

## 关联页面

- [千寻智能技术路线](./spirit-ai.md)：对照 uDAS、不同版本和 Moz 系列本体。
- [Spirit v1.5](./cn-os-spirit-v1-5.md)：前代数据多样性与 VLA 发布。
- [VLA 方法](../methods/vla.md) · [动作分块](../methods/action-chunking.md) · [移动操作](../tasks/loco-manipulation.md)。

## 参考来源

- [官方技术文章、源码和模型核验归档](../../sources/blogs/spirit_ai_spirit_v1_8.md)
- [官方技术全文](https://www.spirit-ai.com/en/research/spirit-v1-8) · [千寻智能发布稿](https://www.prnewswire.com/news-releases/spirit-ai-launches-spirit-v1-8-to-make-every-hour-of-robot-training-data-count-302959854.html)

## 推荐继续阅读

- 做本体适配前先读原文 §2.2–2.3，确定上下游的零样本定义；部署时再对照 Franka 示例和检查点的输入输出约定。
