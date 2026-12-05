# Symbiosis-Robotics/HUMANO 官方代码与数据

- **来源：** [官方仓库](https://github.com/Symbiosis-Robotics/HUMANO) · [固定代码快照](https://github.com/Symbiosis-Robotics/HUMANO/tree/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b) · [项目主页](https://symbiosis-robotics.github.io/HUMANO/)
- **机构：** 共生知行（Symbiosis Robotics）
- **核对范围：** README、许可及第三方说明、数据布局与格式、现行策略接入和评测指南、公开数据仓快照索引、历史 GR00T 微调／模型接入页及当前 policy server/client 的主要调用。未下载全量数据包。
- **通读：** 已完成

- 现行：[数据布局](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/data/README.md) · [数据字段](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/docs/data/format.md) · [评测及策略接入](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/docs/benchmark/evaluation.md) · [仿真资产](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/docs/data/resources.md)。
- 历史：[GR00T N1.7 抬箱微调](https://github.com/Symbiosis-Robotics/HUMANO/blob/e492ac8169a27e9aa226f7dc2835a454c6d15269/docs/gr00t.md) · [模型接入](https://github.com/Symbiosis-Robotics/HUMANO/blob/e492ac8169a27e9aa226f7dc2835a454c6d15269/docs/models.md)。当前 main 不再有这两个旧路径。旧训练流程须匹配原版本数据与环境；当前评测使用现行文档。
- [Hugging Face 快照](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO/tree/9a5e0ab7c8d85c742c64693fc08838c996d3c750) 公开、未设门槛，卡片标 Apache-2.0；8 套件目录共 100 个任务 ZIP。每个任务按官方数据说明包含 50 条 ID 训练演示、25 个 ID 和 7 × 25 个 OOD 评估初始配置。另有 [ModelScope 镜像](https://www.modelscope.cn/datasets/SymbiosisRobotics/HUMANO)。资产与第三方组件单独授权；代码根目录 MIT。
- 代码包含六种推理实现与自定义适配器接口。官方清单中 per-suite 基线权重、joint 结果及权重仍待发布；评测示例中的检查点路径需自行提供，不视为已发布训练权重。
- 运行时读取 [server.py](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/src/humano/policy/server.py) 和 [client.py](https://github.com/Symbiosis-Robotics/HUMANO/blob/4e6dd575cd2e22b9d9830c9a8980a3c1128a825b/src/humano/policy/client.py)。本地执行 CPU 合成接口测试，健康响应、重置、有效输出和非法输入拒绝等 6 项通过。未实跑模型、仿真、训练或真机。
- [论文档案](../papers/humano_arxiv_2611_41337.md)。
