---
type: entity
project_id: context-language-models
arxiv: "2609.37725"
code: https://github.com/facebookresearch/context-language-models
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
summary: "将运行历史表示为可编辑上下文，模型按需合并、删减和重新组织，而不是仅让外部调度器在窗口溢出时截断。"
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/ai-model-serving-inference.md
sources:
  - ../../sources/papers/context-language-models-arxiv.md

original:
  - ../../sources/papers/context-language-models-arxiv.md
  - ../../sources/repos/context-language-models.md
---

# 可编辑上下文的语言模型 | Context Language Models

## 一句话定义

将运行历史表示为可编辑上下文，模型按需合并、删减和重新组织，而不是仅让外部调度器在窗口溢出时截断。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| CLM | Context Language Model | 将工作上下文作为可编辑对象 |

## 为什么重要

工作历史反复增长时，区分被保护的指令和可编辑后缀；评估是否误删仍需用到的证据。

## 核心机制

将运行历史表示为可编辑上下文，模型按需合并、删减和重新组织，而不是仅让外部调度器在窗口溢出时截断。

```mermaid
flowchart LR
  question["可编辑上下文的语言模型"] --> method["将运行历史表示为可编辑上下文，模型按需合并、删减和重新组织，而不是仅让外部调度器在窗口溢出时截断"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

BrowseComp-Plus 在 32K 上为 59.4%；对最强对照改善 11.4%（相对值），论文的 21.5% 节省是前缀复用 FLOPs，不是实际发票或时延。

## 本轮原文复核

把 §5 的两个实验分开：32K BrowseComp-Plus 的 59.4% 与 +11.4% 相对准确率来自 CLM 对比；图 9 则固定为 60.2% 准确率，比较 SCR，前缀复用计算量为每题 10.98→7.14 PFLOPs。附录 B 说明部分混合循环模型只在请求边界缓存循环状态，改写后未变前缀仍可能重新预填充。

## 与其他方法对比

BrowseComp-Plus 在 32K 上为 59.4%；对最强对照改善 11.4%（相对值），论文的 21.5% 节省是前缀复用 FLOPs，不是实际发票或时延。

## 源码运行时序图

静态核对 [固定提交 46608f8](https://github.com/facebookresearch/context-language-models/tree/46608f8d40b64eae1589c3f1f460f9a8f44f9029)。未运行评测或模型。

```mermaid
sequenceDiagram
  participant H as clm-harbor CLI
  participant A as ClmAgent
  participant E as ContextEnv
  participant C as Context reconciliation
  H->>A: 注册 clm-minimal 并开始任务
  A->>E: 发起上下文编辑
  E->>C: 校验改写并保留受保护前缀
  C-->>A: 返回整理后的消息
```

## 工程实践与局限

工作历史反复增长时，区分被保护的指令和可编辑后缀；评估是否误删仍需用到的证据。附录 D 将上下文压力定义为累计输入与窗口大小的比，答卷仍须进入评分使用的上下文。附录 F–G 显示较小模型编辑次数较少，长窗口下的词元数自估计也容易偏离实际计数。

## 结论

BrowseComp-Plus 在 32K 上为 59.4%；对最强对照改善 11.4%（相对值），论文的 21.5% 节省是前缀复用 FLOPs，不是实际发票或时延。

## 关联页面

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)

## 参考来源

- [Context Language Models 官方实现](../../sources/repos/context-language-models.md)

- [论文与核对记录](../../sources/papers/context-language-models-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2609.37725)
