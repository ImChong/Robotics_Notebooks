# nanolize 官方项目、技术报告与源码

> 来源归档（repo）

- **原文：** [官方仓库](https://github.com/NVlabs/nanolize) · [官方项目页](https://nvlabs.github.io/nanolize/) · [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354)。
- **核查快照：** [749b983b059d8ccc957b9e717709bb68a011b1b7](https://github.com/NVlabs/nanolize/tree/749b983b059d8ccc957b9e717709bb68a011b1b7)，Apache-2.0。
- **通读：** 已完成
- **核查范围：** 官方 README、项目说明、技术报告的方法与评测；固定源码的 [插件入口](https://github.com/NVlabs/nanolize/blob/749b983b059d8ccc957b9e717709bb68a011b1b7/.codex-plugin/mcp.json)、[CLI 入口](https://github.com/NVlabs/nanolize/blob/749b983b059d8ccc957b9e717709bb68a011b1b7/src/nanolize/cli.py)、[冻结契约](https://github.com/NVlabs/nanolize/blob/749b983b059d8ccc957b9e717709bb68a011b1b7/src/nanolize/job_tools/freeze.py#L3648)、[候选验收](https://github.com/NVlabs/nanolize/blob/749b983b059d8ccc957b9e717709bb68a011b1b7/src/nanolize/job_tools/acceptance.py#L1005)和[交付](https://github.com/NVlabs/nanolize/blob/749b983b059d8ccc957b9e717709bb68a011b1b7/src/nanolize/job_tools/deliver.py#L1247)。静态核查，未安装插件、调用模型或重写其他仓库。
- **核查日期：** 2026-12-15。
- **对应节点：** [nanolize](../../wiki/entities/nvlabs-nanolize.md)。
