# Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.02332v1) · [HTML](https://arxiv.org/html/2612.02332v1) · [PDF](https://arxiv.org/pdf/2612.02332v1) · [作者项目](https://lumine2-ai.org/)
- **作者与日期：** Weihao Tan 等，2026-12-01 提交 v1。论文列有南洋理工大学、新加坡国立大学、上海交通大学、布里斯托大学、苏黎世联邦理工学院、新加坡管理大学及独立研究者。
- **通读：** 已完成
- **核对范围：** v1 §§1–9、伦理声明、附录 A–E；重点核对训练/推理及长时评测协议、图 6–8 与图 11–13，另静态核对官方运行代码与模型和数据入口。
- **核对日期：** 2026-12-06。

| 位置 | 用来核对 |
|---|---|
| §§3–5、附录 A | Qwen3.5-9B、动作监督及推理监督、采集与公开数据口径 |
| §6、附录 B | SASH 两种时间尺度、推理引擎、同卡和分机性能条件 |
| §§7–8、附录 C | 短任务能力评测与长时间作者运行分开；见过的游戏、只进过预训练的游戏、未见游戏/资料片分开 |
| §9、附录 D–E | 长时目标漂移、重复探索和新机制适应；游戏异常与提示词口径 |

## 公开产物

- [官方仓库固定提交](https://github.com/LumineResearch/Lumine2/tree/1da0ad536fb58c0201bc15326ee136af7ae62226)：Linux 推理服务及 Windows 评测客户端；核对了客户端循环、图像编码、响应解析、输入执行及服务端历史更新。仓库不是从零训练的一键流水线。
- [Lumine2](https://huggingface.co/LumineResearch/Lumine2)、[Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) 与 [Lumine2-data](https://huggingface.co/datasets/LumineResearch/Lumine2-data)。作者标注自身代码与权重 Apache-2.0，公开数据材料与标注 CC BY 4.0；不转授第三方游戏版权。
- 没有下载完整数据、加载权重或运行游戏；结果是论文及仓库所记录的作者证据。

知识归纳：[Lumine 2 独立详情](../../wiki/entities/paper-lumine2-2612-02332.md)。
