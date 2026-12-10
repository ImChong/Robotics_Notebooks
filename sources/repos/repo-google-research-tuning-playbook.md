# google-research/tuning_playbook：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/google-research/tuning_playbook
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、完整文件树（共 17 个对象）、`LICENSE`、`CONTRIBUTING.md` 与 `README.md`（提交 `7554a51f5d`）。
- **通读：** 已完成
- **核对的提交：** `7554a51f5d3002ba90308d39701b586f5a9b962e`
- **README：** https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md
- **维护方短描述：** A playbook for systematically maximizing the performance of deep learning models.
- **核对结论：** 该仓库是由 Google Research（Brain Team）及合作者撰写的《Deep Learning Tuning Playbook》纯文档工程手册，仓内仅包含 `README.md`、13 张实验示意图（`assets/*.png`）、`CITATION.bib`、`CONTRIBUTING.md` 与 `LICENSE`，无可执行训练代码或软件库。手册围绕监督/自监督深度学习项目的系统化调参方法论展开，涵盖启动新项目时的架构/优化器/批大小/初始配置选择、基于科学假设与“探索-利用”权衡的增量调参循环（区分 scientific、nuisance 与 fixed 超参数）、受计算受限（compute-bound）与非计算受限场景下的训练步数决策，以及输入流水线、检查点选择、实验追踪、BatchNorm 与多机训练工程细节。文档与图表以 CC-BY-4.0（Creative Commons Attribution 4.0 International）许可证发布，明确标注并非 Google 官方支持产品，且未针对特定硬件或框架给出可执行基准代码。
- [README.md](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- [LICENSE](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/LICENSE)
- [CONTRIBUTING.md](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/CONTRIBUTING.md)
