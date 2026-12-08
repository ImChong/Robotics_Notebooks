# FlyBrainLab

> 一手资料归档

- **原文：** <https://elifesciences.org/articles/62362>
- **核对范围：** 2026-12-08，通读 eLife 2021;10:e62362 期刊正文、六个用例、材料方法及附录 1–4，含 Lamina 模型流程。
- **通读：** 已完成

## 本批核对

- **机制**　NeuroNLP 把文本查询翻译为 NeuroArch 图查询，FFBO 用路由 RPC 及发布订阅连接前后端。NeuroGFX 支持改写模型与参数，Neurokernel 取版本化电路并异步执行。在附录 4，Lamina 样例由骨架、突触矩阵导入，模型存入 NeuroArch 后可重取和消融。
- **评测**　三个中央复合体模型用相同 35 秒刺激，移除刺激后仅 B 与 C 继续保持活动峰；Hemibrain 与 FlyCircuit 的嗅觉模型用不同连接来源，响应存在时序差异。
- **适用范围**　FlyCircuit 中相关连通性为推断，Hemibrain 的连接来自数据。公开客户端后端可查询，论文安装说明中的写库和 Neurokernel 执行需要完整部署及对应权限。

- [论文页面](https://elifesciences.org/articles/62362)
- [论文 PDF](https://cdn.elifesciences.org/articles/62362/elife-62362-v2.pdf)
