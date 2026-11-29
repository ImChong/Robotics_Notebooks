# Nav4Manip：从导航到灵巧移动操作的双向协同 / Nav4Manip: From Navigation to Dexterous Mobile Manipulation through Co-Evolution

- **作者：** Yusen Feng、Zixi Kang、Zhijun Yin、Changxiao Liu、Tianhong Gao、Jiazhao Zhang、Jiahang Liu、Libin Liu、Zhizheng Zhang、He Wang
- **机构：** 北京大学（Peking University）、银河通用（Galbot）、通义千问团队（Qwen）
- **版本：** arXiv:2611.34655v1，2026-11-25。
- **原文：** [摘要](https://arxiv.org/abs/2611.34655) · [HTML](https://arxiv.org/html/2611.34655v1) · [PDF](https://arxiv.org/pdf/2611.34655v1)
- **项目：** [作者项目页归档](../sites/nav4manip.md)
- **核对范围：** v1 正文、数据构建、算法、表 2–3、附录部署与额外实验、表 14/16；对照作者项目页及勘误。未运行训练或实机。
- **通读：** 已完成

## 方法与证据

- §3：导航以 R2R、RxR、ObjectNav 等既有导航数据和自建配对数据联合训练，学习到达与可操作性；由下游操作结果验收策略产生的轨迹，筛选后 RFT，最后验证反事实修正并监督微调导航策略（作者称 RLAIF）。
- 附录 C、表 16：前三阶段操作 WAM 固定；训练出导航策略后，改用实际停靠分布采集操作数据并后训练 WAM，分别比较 100 次仿真与 30 次真机试验。
- 表 2 报告 NAV-N-MANIP 指令跟随和 ObjectNav 的结果，所有表内导航方法用相同下游评估接口；其 56.31% / 48.15% 端到端成功不等于表 16 的后训练比较。

- **Wiki：** [Nav4Manip](../../wiki/entities/paper-nav4manip.md)
