# Toward Universal Skeleton-Based Action Recognition across Heterogeneous Skeletons and Open Vocabularies

- **作者：** Jidong Kuang、Hongsong Wang、Jie Gui、Yuan Yan Tang、James Tin-Yau Kwok。
- **原文：** [arXiv:2604.17013v2](https://arxiv.org/abs/2604.17013v2) · [PDF](https://arxiv.org/pdf/2604.17013v2) · [作者项目页](https://jidongkuang.github.io/projects/Universal-Skeleton/)。
- **通读：** 已完成
- **核对范围：** v2 正文Ⅰ–Ⅵ、表 I–IX 与补充 A–C（统一骨架、标注构建与结果）；PDF SHA-256 `20d6155831fa5b1623555fb68c784a619ae83e12a7d7e8de6c963b63c7ddbb39`。v1 的题名与作者列表不同，正文现在以 v2 为准。
- **对应源码：** [496edc6579ed](https://github.com/jidongkuang/Universal-Skeleton/tree/496edc6579ed7305502fef008ba91983d0571ced)，读取 README、配置、统一骨架、双流模型、训练/评估入口与评分函数。公开训练对完整样本、独立时空流以及片段/身体部位施加对比项；发布的表 II 评估用训练检查点和指定域数据，并不等于零样本表 V 配置。检查点由 README 列出，未下载。
- **结果边界：** 表 V ZSL 43.26%，GZSL 调和均值 33.24%；表 VI NW-UCLA 无分类头 43.5%，训练线性分类头 93.5%。实验只覆盖人体骨架，跨机器人形态表现没有验证。未执行训练或硬件。
