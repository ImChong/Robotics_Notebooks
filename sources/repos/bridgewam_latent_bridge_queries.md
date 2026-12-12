# BridgeWAM 官方仓库

> 来源归档（repo）

- **标题：** BridgeWAM: Bridging Video and Action Experts via Latent Bridge Queries
- **类型：** repo
- **链接：** https://github.com/jxfang04/BridgeWAM-code
- **arXiv：** <https://arxiv.org/abs/2610.14746>
- **入库日期：** 2026-10-14
- **一句话说明：** 用潜在桥接查询汇聚视觉、语言与本体信息，动作专家按需读取，避免视频与动作专家逐层密集耦合。
- **沉淀到 wiki：** [`wiki/entities/paper-bridgewam-latent-bridge-queries.md`](../../wiki/entities/paper-bridgewam-latent-bridge-queries.md)

## 开源状态

- **已开源**：仓库可达。 仓库内容以 README 与 release 为准（本次仅用 `git ls-remote` 核实可达，未逐个阅读 README）。

## 固定源码复核

- [`63a9af57` 入口](https://github.com/jxfang04/BridgeWAM-code/blob/63a9af57d2bcf8b377403a5f14527b4c54a307e6/experiments/libero/eval_libero_single.py)：本图只对齐公开 LIBERO 单进程模拟入口：默认动作请求走 infer_action，显式打开视觉诊断时改走 infer_joint；诊断路径不是部署默认测时路径。
- 按稳定提交静态读代码；未安装依赖、加载检查点或运行仿真/真机。
