# Cog-WM 1.5 与 Bi-Agent 技术报告

- **类型：** 官方技术报告
- **机构：** 具脑磐石（EBKernel Technologies）
- **项目页：** <https://www.ebkernel.com/research/cog-wm-1.5/>
- **正文：** <https://www.ebkernel.com/research/cog-wm-1.5/article.md>
- **报告发布：** 2026-12-08（官网技术博客；正文包含 12-12 榜单快照）
- **核验日期：** 2026-12-25
- **核对范围：** 网站五章 Markdown 正文、图1–8说明、表1–2、案例及论文；对比官方榜单提交 #41。未取得钉钉视频原始轨迹，未取得公开完整代码、权重。
- **通读：** 已完成
- **知识节点：** [EBKernel Cog-WM 路线](../../wiki/entities/ebkernel-cog-wm.md)

报告提出时间/事件双尺度预训练、跨层融合和元认知记忆；论文 v1 实测的是独立 Future-all 原有 token 的1秒辅助监督，不是稀疏事件 query 和自适应 KV 融合，历史 Harness 不跨 episode 写回。官方报告表1 “Ours（Real）” 65.2 是可部署接口配置在 RoboCasa 仿真榜单的数值；原始 11-04 提交说明详见关联归档，当前排名已改变。

- [LHMM 论文](../papers/ebkernel_cog_wm_lhmm_arxiv_2612_04008.md)
- [榜单记录](ebkernel-cog-wm-lhmm-leaderboard.md)
