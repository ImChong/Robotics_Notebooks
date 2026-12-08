# Agentic Data Curation 官方实现与发布工件

- **来源：** [作者项目页](https://xinyuezhu.com/agentic-data-curation/) · [代码固定快照](https://github.com/XinyueZhuXY/agentic-data-curation/tree/64349f98b987be674bc0ed4d735e70dd64fadc10)
- **机构：** 加州大学伯克利分校（UC Berkeley）、英伟达（NVIDIA）
- **核对范围：** 官方项目介绍、README 与 LICENSE、工具与训练调度、驱动、节点失败分析入口、发布说明、复评说明、公开 HF 文件元数据。
- **通读：** 已完成

- MIT 代码包含 GaP 特权教师、训练 recipe、失败分析、代理循环和独立评测脚本。上游基准、数据和仿真资产保留各自许可。
- [权重快照](https://huggingface.co/xinyue-zhu/agentic-data-curation/tree/9fddbcc718f9059d3826c7ccd21f1f0c171aa6c5)（卡片 MIT）及[演示快照](https://huggingface.co/datasets/xinyue-zhu/agentic-data-curation-demos/tree/b62cb37c6fd3236eb225f3076788bafa2d36341a)（卡片 CC BY 4.0）未设访问门槛，索引均见 13 个设置目录。权重不含优化器状态，不重传原基准演示；RoboSimStudio 两个任务的演示图像未托管，项目说明需用仿真重新采集。
- [复评说明](https://github.com/XinyueZhuXY/agentic-data-curation/blob/64349f98b987be674bc0ed4d735e70dd64fadc10/docs/reproduction.md)区分已复评及未在该脚本重评的检查点；作者公开的 MimicGen Coffee 最终 ACT 复评为 197/200，两个 RoboSimStudio 设置未在此脚本复评。
- [运行入口](https://github.com/XinyueZhuXY/agentic-data-curation/blob/64349f98b987be674bc0ed4d735e70dd64fadc10/agent/README.md)描述调度器、预算台账、开发反馈和提交；代码公开不等于任意环境可直接启动。只核对 Bash/Python 语法、公开工件索引及数值，不启动代理、不加载权重，也未跑仿真或真机。
- [论文全文归档](../papers/agentic_data_curation_arxiv_2612_06252.md)。

- **论文发布后更新：** [2026-12-07 的差异](https://github.com/XinyueZhuXY/agentic-data-curation/compare/64349f98b987be674bc0ed4d735e70dd64fadc10...f3bc1c20dfe655c3c26585d4d0c64d31dfd3de6d)仅修改 `agent/controller/ctl.py` 的采集种子分配。区间由固定 50,000 改为按采集量预留，由 `demo_seed_next` 记录下一起点，兼容已有账本。这里记录源码差异，不将新提交当作论文结果的复跑。
