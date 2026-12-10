---
type: entity
project_id: ai-xue
project: https://aporiafox.github.io/AI-Xue/
code: https://github.com/aporiafox/AI-Xue
status: complete
updated: 2026-12-08
tags: [book, llm, transformer, ai-education]
summary: "高健坤主编的双册 AI 通识读物，用高中数学解释注意力、采样、模型表决和协作边界，配套 PDF 和互动实验。"
original: ../../sources/books/gao-ai-xue.md
sources:
  - ../../sources/books/gao-ai-xue.md
related:
  - ../concepts/transformer.md
  - ../methods/bc-with-transformer.md
  - ../methods/agent-tool-use-interface.md
  - ./llms-from-scratch-raschka.md
---

# 《AI学》：高中人工智能通识实验教材 | AI-Xue: High School AI Literacy Textbook

## 一句话定义

高健坤主编的两册 AI 通识读物，以高中教材体例组织大模型案例，再用向量、概率与不等式解释案例背后的机制。v1.0.0 上册 97 页，下册 81 页。

## 英文缩写速查

| 缩写 | 英文全称 | 在教材里的用途 |
| --- | --- | --- |
| BPE | Byte Pair Encoding | 用合并规则解释一段文本如何被切成词元 |
| KV | Key–Value | 用键和值的缓存说明推理显存开销 |
| MoE | Mixture of Experts | 区分模型总参数量与一次前向激活的参数量 |

## 为什么重要

这套书适合先建立对注意力、采样、算力和验证的定量直觉，再去读模型论文或工程代码。上册图 1-6 借《最后的晚餐》的构图画模型生态，是导读插图，不是模型排名或性能对比。

## 核心原理

- **上册：先观察。** 从 Transformer 和模型交互现象切入，覆盖模型风格、推理、长上下文、开放权重、多模态、智能体权限及幻觉核查。
- **下册：再计算。** 附录汇总 20 条内容（11 条编号微定理、9 条方程或判据），覆盖词向量、注意力、采样、硬件瓶颈、偏好与抽样、感知生成及人机协作。项目页提供 5 个滑块实验，不是 20 个定理的全量在线实现。
- **例：多数表决。** 在二选一、三路独立且单路正确率同为 0.30 的模型下，表决正确率为 0.216；真实模型可能共享数据与错误，对这类模型不能直接套独立假设。

```mermaid
flowchart LR
    A["上册：观察模型表现"] --> B["下册：写出假设与变量"]
    B --> C["纸笔推导，再代入边界条件"]
    C --> D["用滑块检查公式的敏感性"]
    D --> E["真实任务另做对照与核验"]
```

## 源码运行时序图

**不适用**：该条目对应开源书籍仓库 `aporiafox/AI-Xue`（Typst 构建文档流），属于知识教材而非策略训练/机器人控制运行时。

## 工程实践

先读下册第 2、3 章，再到互动站改变序列长度或温度。把理论缓存量与实测显存、概率变化与任务正确率分别记录；对机器人策略还要独立看闭环执行。例如，下册例题 2.2 在 32 层、单头 128 维、FP16、单条 10 万词元的设定下，将 KV 头数从 32 改为 8，估算缓存从 52.43 GB 降至 13.11 GB；这是十进制 GB 的纯缓存账，不含权重、其他运行内存或端到端延迟。源码可生成双册 PDF；发布脚本中的 300 DPI 是对图像下采样的设置，不是文字与公式被栅格化，也不表示原始素材都具有该细节。

```mermaid
sequenceDiagram
    participant U as 教材维护者
    participant B as build_release.py
    participant T as Typst
    participant G as Ghostscript
    U->>B: 启动双册发布构建
    loop 上册与下册
        B->>T: 编译分册 main.typ
        T-->>B: 返回母版 PDF 字节
        B->>G: 对临时 PDF 执行印刷配置与图像下采样
        G-->>B: 返回压缩 PDF
        B->>B: 按大小上限重试质量设置并复制发布文件
    end
```

## 局限

这是作者发布的通识实验读物；高中教材体例不等同于经审定的学校教材。课堂公式与网页模拟是入门模型，不替代系统实测。注意力的凸组合界只约束该加权平均，不约束含输出投影、残差和后续层的整个网络；温度只改变固定分数下的抽样概率，不校准事实正确率。教材图文和 PDF 采用 CC BY-NC-SA 4.0；MIT 适用于模板与绘图脚本，不表示教材可商用。

## 关联页面

- [Transformer](../concepts/transformer.md)：从下册的注意力代价转到具体架构。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：将序列模型迁移到机器人动作建模。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：进一步理解工具参数、返回值和权限边界。
- [Build a Large Language Model (From Scratch)](./llms-from-scratch-raschka.md)：从通识推导转入动手实现。

## 参考来源

- [双册 PDF、许可与固定源码](../../sources/books/gao-ai-xue.md)

## 推荐继续阅读

- [互动微定理实验](https://aporiafox.github.io/AI-Xue/)
- [双册 PDF 发布页](https://github.com/aporiafox/AI-Xue/releases/tag/v1.0.0)
