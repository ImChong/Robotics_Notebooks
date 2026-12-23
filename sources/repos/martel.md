# Martel 公开实现与资源核查

- **核对日期：** 2026-12-23
- **项目页：** [World Labs Martel](https://worldlabs.ai/blog/martel) · [博客归档](../sites/martel.md)
- **论文：** [技术报告归档](../papers/martel_arxiv_2612_35454.md)
- **核对入口：** 项目页头尾、技术报告区与报告全文、arXiv 条目、[World Labs GitHub](https://github.com/worldlabsai) 公开仓库及 Hugging Face 的 Martel 模型和数据集搜索。
- **开放状态：** 截至核对日，官方公开了报告和预生成场景演示，未找到 Martel 模型实现或发布承诺。

| 资源 | 实际可获取情况 |
|---|---|
| 学术材料 | 官网 PDF、arXiv v1 和论文排版源文件。arXiv 条目链接的是[非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)。 |
| 训练、推理代码与权重 | 未找到官方仓库、可运行入口或 checkpoint，亦未找到对应的代码或权重许可证。 |
| 训练与评测数据 | 报告披露原生 3D 资产、带位姿 RGB-D 和 Pax Dei 合作来源，未提供公开数据下载、划分清单或数据许可。 |
| 演示及生成服务 | 博客提供浏览器查看与视频，未找到面向复用的演示资产发行包、独立许可或 Martel 生成 API。 |
| 相关官方工具 | [Spark](https://github.com/sparkjsdev/spark) 提供可运行的 3D 高斯渲染器，许可为 MIT，覆盖其仓库代码。[Atlas 技术博客](https://worldlabs.ai/blog/atlas-paper) 的 API 与权重发布计划归属 Atlas。 |

没有可用于核对 Martel 训练或推理调用链的官方入口。复现所需的模型实现、权重与数据仍缺失。
