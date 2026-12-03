# SLD：SLDAgent 与 SLDBench 官方实现

- **入口：** [linhaowei1/SLD](https://github.com/linhaowei1/SLD)，核对提交 [df9d125](https://github.com/linhaowei1/SLD/tree/df9d125389751e31124319c0e18d08c4d5c00f78)。
- **论文与数据：** [论文归档](../papers/sldagent_arxiv_2507_21184.md) · [官方 SLDBench](https://huggingface.co/datasets/pkuHaowei/sldbench) · [评测结果文件](https://huggingface.co/datasets/pkuHaowei/scaling_law_discovery_results)。
- **开放范围：** 公开任务配置、公式种子、评测器、数据。该提交 README 自述 MIT，但树根未见 README 所指向的许可证文件；复用前核实。
- **核对范围：** 静态阅读批处理入口、固定基准公式、拟合/测试分路、数据列映射与条件分组；未调用模型接口、未执行生成程序，未复跑论文结果。

公开实现中，批处理入口为 `scripts/run.sh`，调用 OpenEvolve 并保存首选程序，再交给 `evaluator.py`。评测器用 `data_loader.load_data` 按任务和 group 加载训练、测试拆分，拟合逻辑和预测函数都来自被评测公式。搜索时的拟合评分与最终外推评分应分别记录。超时不是安全隔离；文中运行图只描述公开评测方向，而非部署步骤。
