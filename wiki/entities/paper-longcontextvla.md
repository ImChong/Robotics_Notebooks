---
type: entity
project_id: longcontextvla
tags: [paper, vla, memory, stanford]
status: complete
updated: 2026-12-10
arxiv: "2612.03534"
project: "https://jwbkim.github.io/longcontextvla/"
summary: "在桌面机器人策略中缓存带时间的俯视图历史，以并行推理监督和分组动作解码处理记忆依赖任务。"
original: ../../sources/papers/longcontextvla_arxiv_2612_03534.md
sources:
  - ../../sources/papers/longcontextvla_arxiv_2612_03534.md
related:
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./paper-simplememvla.md
---

# LongContextVLA：用显式推理扩展机器人视觉记忆 | Scaling Robot Memory to Hundreds of Images via Reasoning

## 一句话定义

将长时俯视图作为可复用的缓存，由同一 VLA 的记忆推理、子任务和动作段预测决定后续操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 从图像、语言及机器人状态预测动作 |
| KV | Key–Value | 注意力键值缓存 |
| OAT | Ordered Action Tokenizer | 把连续动作段编码为有序离散 token |

## 为什么重要

杯下物体已被遮住或收纳位置取决于使用次数时，单帧无法确定下一动作。论文问的是密集长历史能否直接进入策略，而不是把每段经历先写成单独的记忆条目。

| 项目 | 信息 |
| --- | --- |
| 机构 | 斯坦福大学（Stanford University） |
| 模型 | Qwen3.5-4B 全层微调；独立拟合并冻结每项任务的 OAT |

## 核心机制

新的俯视帧加入持久历史后记录 KV 长度并保存 GatedDeltaNet 的卷积与递归状态。当前双腕图、本体状态和推理等只加入本轮，发出动作后恢复保存的状态并裁掉这部分 KV。并行推理用一次前向处理预留位置，其隐表示供子任务与动作预测，**不把解码得到的推理文字再喂回模型**。动作 token 在组内并行、组间依次预测。两类任务分别保留 120 和 272 张 2 Hz 俯视帧；30 Hz 动作段分别为 30 和 45 步。

```mermaid
flowchart LR
    F["新俯视帧"] --> C["更新历史缓存并保存边界"]
    C --> P["拼入当前腕相机、状态和推理位置"]
    P --> R["并行推理隐表示与子任务"]
    R --> A["分组预测动作 token 并由 OAT 解码"]
    A --> E["执行动作"]
    E --> T["恢复历史状态并裁去临时 KV"]
    T --> C
```

## 工程实践与局限

持久缓存须在本轮动作发送后恢复至已写入最新俯视帧的位置，不应把本轮生成的 token 当成视觉记忆。记录缓存长度、首决策与缓存热态时延，并分别测快速突发事件和长遮挡。固定俯视历史无法代替移动视点记忆；并行文字可能不连贯，不宜当作逐步因果解释。

**源码运行时序图：不适用。** 官方代码预告仓在固定提交仅有 README，无可运行入口或已确认权重；上图是论文机制。

### 源码运行时序图

**不适用**：官方入口 https://github.com/jwbkim/longcontextvla-code 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 评测与对比

- 真实桌面任务平均 **74.4%**，对照 SimpleMemVLA **44.4%**；按五次换位、六次换位和抽屉收纳三个设置平均，各 30 次。相对同架构只监督子任务版本高 **23.3 个百分点**。仅训练时加自回归文字监督的版本不是同一设置，未获得同幅度收益。
- 离线子任务预测的正确率不是真机完成率。视频提示分类用不生成推理的变体，三物训练分布 **10/10**、五物分布外 **9/10**，与前述三项真机平均不混报。
- 单张 H100 的独立延迟测试报告 258k 视觉 token（约 3,600 帧）**381 ms**，约 100 万 token（13,900 帧）**824 ms**。测试说明容量与耗时，不代表完成了数小时任务，也不是机器人全链路控制周期。

## 结论

长视觉历史只有在策略学会读取正确证据时才有用；缓存与分组解码主要解决重复计算。

- 用不可从当前帧判断的清晰反事实任务测记忆。
- 同时报告真实执行、离线预测与推理时延，别互换分母。
- 不把 H100 容量测试外推为长时真机自治。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [视觉语言动作策略](../methods/vla.md) · [动作分块](../methods/action-chunking.md)
- [桌面操作](../tasks/manipulation.md) · [SimpleMemVLA](paper-simplememvla.md)

## 参考来源

- [论文与项目归档](../../sources/papers/longcontextvla_arxiv_2612_03534.md)

## 推荐继续阅读

- [官方项目页](https://jwbkim.github.io/longcontextvla/)
