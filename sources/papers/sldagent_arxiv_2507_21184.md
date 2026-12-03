# Can Language Models Discover Scaling Laws?

- **作者：** Haowei Lin、Haotian Ye、Wenzheng Feng、Quzhe Huang、Yujun Li、Hubert Lim、Zhengrui Li、Xiangyu Wang、Jianzhu Ma、Yitao Liang、James Zou。
- **发表：** ICLR 2026，[会议论文档案](https://proceedings.iclr.cc/paper_files/paper/2026/hash/636d57c09a5baacd83722639265802f6-Abstract-Conference.html)。预印本 arXiv:2507.21184v5，2026-01-22。
- **原文：** [摘要](https://arxiv.org/abs/2507.21184v5) · [PDF](https://arxiv.org/pdf/2507.21184v5) · [HTML](https://arxiv.org/html/2507.21184v5)。
- **官方项目：** [SLD](https://linhaowei1.github.io/scaling_law_discovery/index.html)。
- **核对范围：** 2026-12-03 核对 v5 方法、主要实验、应用与局限，包含附录中八种数据拆分、污染讨论、指标、消融、提示与配置。
- **通读：** 已完成

§2 的任务是对更大或未见设置做外推，而不是把已见点拟合到满分。§3 将经验公式和拟合方法分作两个子程序共同优化，搜索只使用可见数据。§4（表 2）对照 GPT-5 配置与人工参考，注意 parallel 持平、U 形任务两者均为负分，及 §4.4 只验证一个指定规模的超参选择实例。§6、附录 A.5 指出公开训练轨迹的预训练污染无法排除，且变量由人指定。

**代码与数据：** [源码核对归档](../repos/linhaowei1-sld.md) · [SLDBench](https://huggingface.co/datasets/pkuHaowei/sldbench)。

**对 Wiki 的映射：** [SLDAgent / SLDBench](../../wiki/entities/paper-sldagent-scaling-laws.md)。
