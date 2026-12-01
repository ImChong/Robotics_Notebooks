# Real2Worlds2Real 官方源码

- **后续公开资料（2026-12-01 核对）：** [2dd0341 的 Titanic 仿真演示示例](https://github.com/real2worlds2real/real2worlds2real/tree/2dd0341306a1910fa1190f1bba4f7dc457b2a85b/examples/titanic)。与原核验提交对比，核心编排及策略代码未变；新增示例不是论文操作任务的真机 worker，也不改变上次 CPU 验证范围。

- **仓库：** <https://github.com/real2worlds2real/real2worlds2real>
- **固定版本：** [576cbd5](https://github.com/real2worlds2real/real2worlds2real/tree/576cbd561ad1853ee90b9a4c331d3029ee499687)
- **项目页：** <https://real2worlds2real.github.io/> · [归档](../sites/real2worlds2real.md)
- **论文：** <https://arxiv.org/abs/2611.31098v1> · [归档](../papers/real2worlds2real_arxiv_2611_31098.md)
- **许可证：** 项目源码和文档 MIT；第三方资产按原许可。
- **开放边界：** 公开 Real2Sim、策略站和端到端编排框架，以及模板与部分可交互资产；不含论文任务专用策略开发代码、手工任务的仿真后端或真机执行 worker。未核实可直接下载完整实验数据与权重。
- **源码导航：** [端到端文档](https://github.com/real2worlds2real/real2worlds2real/blob/576cbd561ad1853ee90b9a4c331d3029ee499687/end_to_end/docs/chain.md) · [链路实现](https://github.com/real2worlds2real/real2worlds2real/blob/576cbd561ad1853ee90b9a4c331d3029ee499687/end_to_end/src/astra_e2e/chain.py)
- **本次验证：** 在 CPU 上以本地测试文件运行官方 `astra-e2e schemas`、`init`、`next`、`status`，核对观测文件 SHA-256、关卡与缺失交付记录被拒绝。不启动代理、Isaac Sim、训练或真机。
- **知识节点：** [Real2Worlds2Real](../../wiki/entities/paper-real2worlds2real.md)
