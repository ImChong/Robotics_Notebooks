---
type: entity
project_id: sam1k
arxiv: "2612.01656"
project: https://fudancvl.github.io/robotics/sam1k/
code: https://github.com/FudanCVL/SAM1K
status: complete
updated: 2026-12-10
tags: [paper, perception, segmentation, tracking, benchmark]
summary: "SAM1K 保留 SAM 2.1 或 SAM 3 权重，通过自适应对象窗口、共享背景记忆与分块输出扩展首帧提示的视频实例跟踪。"
original:
  - ../../sources/papers/sam1k_arxiv_2612_01656.md
sources:
  - ../../sources/papers/sam1k_arxiv_2612_01656.md
  - ../../sources/repos/sam1k.md
related:
  - ./paper-sam2.md
  - ./paper-sam3.md
  - ../methods/robot-visual-perception.md
---

# SAM1K：用冻结的 SAM 跟踪逾千对象 | Tracking over a Thousand Objects with Frozen SAM

## 一句话定义

复旦大学的 SAM1K 是一种不重新训练的提示式视频分割跟踪方法：保留 SAM 2.1 或 SAM 3 的权重，把对象专属计算限制在小窗口，多个对象共享背景。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SAM | Segment Anything Model | 冻结使用的分割跟踪模型 |
| VOS | Video Object Segmentation | 从指定对象提示开始，逐帧追踪掩码 |
| IoU | Intersection over Union | 衡量预测和标注的掩码重合 |
| IDF1 | Identity F1 Score | 衡量身份一致的关联质量 |
| OOM | Out of Memory | 给定条件下显存耗尽 |

## 为什么重要

拥挤场景中的全帧对象专属计算会随对象数放大。相比通用的[机器人视觉感知](../methods/robot-visual-perception.md)，SAM1K 解决的是已初始化对象的身份保持与掩码传播，而不是持续发现新物体。它把 [SAM 2](paper-sam2.md)／[SAM 3](paper-sam3.md) 的既有感知能力与密集对象的算力分配分开。

## 核心原理

1. 图像编码跨对象共享。记忆分为每帧一份背景记忆和各对象的局部补丁；窗外少量卫星 token 保留对对象专属记忆和指针的访问。
2. 以过去的掩码状态为线索生成自适应窗口，在软帧时预算下分配窗口尺度；把对象窗口的注意力与共享路径按正确归一化合成。合成计算可精确，不表示裁窗后与全帧推理逐像素等价。
3. 每帧更新对象专属记忆，分块把低分辨率 logits 合并为像素标签，并保留首帧提示 ID。代码也可产出独立对象 logits，用于不受单像素标签竞争影响的掩码评测。

```mermaid
flowchart LR
  I["首帧掩码或正点提示"] --> O["对象 ID 与局部记忆"]
  F["后续视频帧"] --> E["共享图像编码与背景记忆"]
  O --> W["预算约束下的对象窗口"]
  O --> S["窗外卫星 token"]
  E --> A["共享与对象注意力合成"]
  S --> A
  W --> A
  A --> D["掩码解码与对象记忆更新"]
  D --> L["逐帧输出标签或低分辨率 logits"]
  D --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as demo.py 或 evaluate.py
  participant A as SAM1K API
  participant B as 冻结 SAM 预测器
  participant W as WindowSAM2 或 WindowSAM3
  C->>A: from_pretrained 与首帧提示
  A->>B: 加载 checkpoint，初始化 JPEG 帧状态
  A->>W: 传入帧、尺寸和按 ID 排序的提示
  loop 逐帧传播
    W->>B: 共享图像特征，按窗口组解码掩码
    W->>W: 读写对象补丁和共享记忆
    W-->>A: 返回低分辨率对象 logits
    A-->>C: 分块合并标签图，或直接返回 logits
  end
```

时序对应 `sam1k/api.py` 的 `from_pretrained`、`track` 和 `labels`，以及 `sam2_window.py` 与 `sam3_window.py` 的帧级传播；`scripts/evaluate.py` 用 `logits=True` 评分，并另存标签图汇总身份指标。

## 评测与结果

| 作者实验 | 结果与口径 |
|---|---|
| 7 个压力测试片段、1,024 个目标，改装的 48 GiB RTX 4090、BF16 | 同实现全窗口对比：SAM1K-2.1 6446→441 ms/帧（14.6 倍）；SAM1K-3 11922→892 ms/帧（13.4 倍）。含编码和预热后帧耗时，不是端到端实时帧率。 |
| MOSE1K 全目标 | Short 五条、每条 300 帧、1,028–1,636 目标；Long 五条、每条 1,000 帧。论文 Short 的 J&F 是 61.5 / 65.3，Long 是 53.1 / 59.8（SAM1K-2.1 / SAM1K-3）。公开仓的 Short SAM1K-2.1 复跑为 61.3，SAM1K-3 为 65.3。 |
| 稀疏和稠密实景 VOS | 论文报告数据集级精度变化均在 1.5 点以内；部分稠密扩充对象只施加计算负载、不参与打分。 |

公开版 SAM 2.1、SAM 3.1、SAM-MT 在 MOSE1K 每段视频上 OOM 是所测版本和协议的结果；部分其他基线通过切块或缩短缓存取得精度，不能解释为原版无论如何都无法运行。

## 对比

| 对照维度 | SAM1K（自适应窗口 + 共享背景记忆） | 原生全窗口 / 基线对比 | 论文实测口径 |
|---|---|---|---|
| **千目标帧耗时（48 GiB RTX 4090, BF16）** | SAM1K-2.1 `441 ms/帧`；SAM1K-3 `892 ms/帧` | 同实现全窗口：SAM 2.1 `6446 ms/帧`（14.6×）；SAM 3 `11922 ms/帧`（13.4×） | 7 个 1,024 目标压力片段（含编码与预热后帧耗时） |
| **MOSE1K 显存可达性** | Short J&F `61.5` / `65.3`（SAM1K-2.1 / SAM1K-3）；Long `53.1` / `59.8` | 公开版 SAM 2.1、SAM 3.1、SAM-MT 在所测每段视频与协议下 OOM | Short 300 帧（1,028–1,636 目标）；Long 1,000 帧 |
| **稀疏与稠密实景 VOS** | 保留冻结上游权重与共享背景记忆 | 原版全帧推理 | 论文报告数据集级精度变化均在 `1.5` 点以内 |

## 工程实践

- 代码和评测工具采用 Apache-2.0；MOSE1K 数据另为 CC BY-NC-SA 4.0。没有额外 SAM1K 权重，需自行安装上游 SAM 和模型检查点。
- 先对齐输出分辨率、掩码是否流式卸载、预热和窗口的硬件成本表，再比较峰值显存与延迟。显存数字是 PyTorch 记录的峰值分配，不包括所有系统占用。
- 源码通过 Python 编译检查，本次未下载权重或执行 CUDA 推理。

## 局限与风险

首帧出现的对象才在本文任务定义内，后来入画或发生分裂的对象未评测。在稠密场景和长时间遮挡后，裁窗可能丢轨；放宽预算通常耗时更多。MOSE1K 是渲染基准，不应直接推断真实工位的安全或控制性能。

## 结论

SAM1K 的价值是以相同基础权重缩小每对象的计算范围，而不是训练一个新的千物体模型。

- 比较速度应先固定目标数、输出、基线实现和硬件。
- 比较稳定性应记录可见帧 IoU、身份一致性以及目标消失后的虚假掩码。
- 需要持续发现新目标时，单独评估检测、重初始化及再识别，不能把首帧跟踪结果直接外推。

## 参考来源

- [论文全文、附录与校对记录](../../sources/papers/sam1k_arxiv_2612_01656.md)
- [官方实现与数据说明](../../sources/repos/sam1k.md)

## 关联页面

- [SAM 2](paper-sam2.md)
- [SAM 3](paper-sam3.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)

## 推荐继续阅读

- [作者项目页与演示](https://fudancvl.github.io/robotics/sam1k/)
- [MOSE1K 官方数据](https://huggingface.co/datasets/FudanCVL/MOSE1K)
