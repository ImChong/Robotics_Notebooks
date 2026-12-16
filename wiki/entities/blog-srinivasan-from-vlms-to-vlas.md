---
type: entity
project_id: srinivasan-from-vlms-to-vlas
project: https://srini-anirudh.github.io/blogs/from-vlms-to-vlas/
status: complete
updated: 2026-12-08
tags: [blog, vla, action-representation, robot-learning]
summary: "从机器人闭环的时延与动作接口出发，对比分箱、FAST、流匹配动作专家与快慢系统；配套 CPU 教学实验。"
original: ../../sources/blogs/srinivasan_from_vlms_to_vlas.md
sources:
  - ../../sources/blogs/srinivasan_from_vlms_to_vlas.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
---

# 从 VLM 到 VLA：机器人控制的动作表征 | From VLMs to VLAs

## 一句话定义

Anirudh Srinivasan 的教程解释如何把图像、语言和机器人状态变成连续动作，并用 CPU 小实验拆解动作分块、推理等待和评测样本量。它不是发布一个新 VLA。

## 英文缩写速查

| 缩写 | 英文全称 | 这里的含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 提供视觉与语言表征 |
| VLA | Vision-Language-Action Model | 利用观测和语言输出可执行动作 |
| DCT | Discrete Cosine Transform | FAST 用于压缩动作块的频域表示 |
| RTC | Real-Time Chunking | 在旧块执行期间计算并衔接新动作块 |

## 为什么重要

同样标成 50 Hz，可能是电机目标的下发频率，不是模型推理频率。选型先问动作是什么、预测多少步、真正执行多少步、下次观测何时生效。数字不分层就无法判断策略何时会停顿，或什么时候来得及响应抓取滑移。

## 核心原理

- **控制闭环。** 用图像、文本和本体观测预测末端增量或关节目标；执行策略会改变下一个输入。动作块降低策略调用频率，但执行前缀过长时也会降低纠偏频率；收集偏离示范后的恢复数据是另一道手段。
- **动作表征。** 单步分箱方便复用离散词表，却有量化和串行解码开销。FAST 用 DCT、量化与 BPE 压缩平滑轨迹；训练更省，不代表生成一定更快。扩散或流匹配头可并行更新整块，但仍需要若干迭代。单模态任务也可能用简单回归，不能把避障玩具例子推广为回归头必然失败。
- **知识来自哪里。** 以 RT-2 和跨本体数据为例，视觉语义泛化与运动技能是不同的增益；更好的物体识别不会凭空给出力、关节单位或控制时序。人类视频没有机器人动作标签，需要单独的对齐手段。

```mermaid
flowchart LR
    O["视觉、语言、本体观测"] --> V["VLM 或策略主干"]
    V --> A["动作表征与解码"]
    A --> Q["选择可执行的动作块前缀"]
    Q --> C["独立控制与安全限制"]
    C --> N["更新观测并重规划"]
    N --> O
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

计时至少分开记录观测到动作块的延迟、预测长度、每次实际执行长度及驱动频率。测试同步与异步时还要看缓冲饥饿、块切换跳变和扰动后的首次新指令，不只看吞吐。评测以独立回合为单位并记录成功判据、干预与硬件；对重复使用同一布局或成对试验，应选与试验设计相符的统计口径。

作者配套仓的 `04_chunk_latency_loop.py` 是合成场景；按固定 80 ms 等待调用。`blend` 模式线性混合已有与新计划，不复现 RTC 的动作补全机制。默认 H 是该示例的动作块长度，不能当作所有策略部署的执行前缀。

```mermaid
sequenceDiagram
    participant S as 04_chunk_latency_loop.py
    participant L as loop.sweep 与 simulate
    participant R as Report
    S->>L: 固定频率，遍历模式、块长、延迟与种子
    loop 模拟的控制步
        L->>L: 依据缓冲余量发起模拟预测
        L->>L: 到达就绪步后写入计划，执行或保持
    end
    L-->>S: 暂停比例、响应时延、切换和跟踪指标
    S->>R: 汇总并写入 TXT 与 JSON
```

## 局限

作者比较表汇总了不同机器人、硬件和评测协议，不构成公平排行榜。CPU 示例用脚本化策略和合成扰动，不训练或部署真实 VLM/VLA，也不替代独立安全限制与真机验收。

## 关联页面

- [同系列前篇：VLM 开始行动](./blog-srinivasan-vlms-that-act.md)：用 GUI 教学环境解释动作定位和闭环验收。

- [同作者：VLM 内部发生了什么](./blog-srinivasan-what-happens-inside-a-vlm.md) — 先查视觉证据有没有影响回答，再进入动作表征与物理闭环。

- [动作分块](../methods/action-chunking.md)
- [视觉语言动作模型](../methods/vla.md)
- [模仿学习](../methods/imitation-learning.md)

## 参考来源

- [作者原文、配套代码与 CPU 核验](../../sources/blogs/srinivasan_from_vlms_to_vlas.md)

## 推荐继续阅读

- [FAST 原论文](https://arxiv.org/abs/2501.09747)
- [Real-Time Chunking 原论文](https://arxiv.org/abs/2506.07339)
