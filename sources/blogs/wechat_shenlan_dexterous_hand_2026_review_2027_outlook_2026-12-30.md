# 2027 年灵巧手要铺开，得解决两件事儿（深蓝具身智能）

> 来源归档（blog / 微信公众号；二手综述线索页，不整篇转存）

- **标题：** 2027 年灵巧手要铺开，得解决两件事儿（副标题：灵巧手的经验，保质期只有一只手？——复盘 2026、展望 2027）
- **类型：** blog
- **公众号：** 深蓝具身智能
- **作者 / 编辑：** 深蓝学院-具身君（编辑｜阿豹；审编｜具身君）
- **原始链接：** https://mp.weixin.qq.com/s/SMpaovJ0VgTCnSeqZ0nhWA
- **发表日期：** 2026-12-30（文内标注 `Dec 30, 2026, 11:18 AM`）
- **入库日期：** 2026-12-30
- **抓取方式：** Orca 内置浏览器读取页面完整正文与元数据（无验证页拦截）
- **版权与定位说明：** 原文声明为公众号原创内容并禁止整篇抓取转存；本归档仅记录条目线索、与本库节点的查重映射及一手来源核对结果，**不作为实验数字、开源状态或行业数据的最终依据**。
- **一句话说明：** 以“跨手复用经验”与“接触实时闭环”为两条主线，盘点 2026 年 10 篇代表性灵巧手论文，并提及工信部 2026 年 11 月发布的灵巧手与训练数据行业标准及 Sharpa 硬件生态现象。
- **通读：** 已完成
- **核对范围：** 已通读公众号文章全文（10 篇论文解读、Sharpa 平台与标准讨论及文末 10 条 arXiv Ref）；对站内此前缺失的 4 篇论文均已通读 arXiv HTML 全文并核查官方项目页、GitHub 仓库与 Hugging Face 入口；对文中提及的 2.5 万台销量与两项工信部标准进行了外部检索交叉核对。

## 查重与 10 篇论文 → 本库节点映射

| # | 论文短名 | arXiv | 文内提及会议 | 本库节点 | 本次处理 |
|---|---|---|---|---|---|
| 1 | EgoScale | [2602.16710](https://arxiv.org/abs/2602.16710) | CoRL 2026 | [paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div](../../wiki/entities/paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) / [egoscale](../../wiki/methods/egoscale.md) | 已有节点（3/3），复用 |
| 2 | T-Rex | [2606.17055](https://arxiv.org/abs/2606.17055) | CoRL 2026 | [paper-trex-tactile-reactive-dexterous-manipulation](../../wiki/entities/paper-trex-tactile-reactive-dexterous-manipulation.md) | 已有节点（3/3），复用 |
| 3 | RLDX-1 | [2605.03269](https://arxiv.org/abs/2605.03269) | — | [rldx-1](../../wiki/entities/rldx-1.md) | 已有节点（3/3），复用 |
| 4 | Do as I Do | [2606.19333](https://arxiv.org/abs/2606.19333) | CoRL 2026 | [paper-do-as-i-do](../../wiki/entities/paper-do-as-i-do.md) | 已有节点（3/3），复用并补反向互链 |
| 5 | UniDex | [2603.22264](https://arxiv.org/abs/2603.22264) | CVPR 2026 | [paper-unidex](../../wiki/entities/paper-unidex.md) | **本次新建**（通读 v1 全文 + 项目页 + GitHub/HF 核查） |
| 6 | SimToolReal | [2602.16863](https://arxiv.org/abs/2602.16863) | RSS 2026 | [simtoolreal](../../wiki/entities/simtoolreal.md) | 已有节点（3/3），复用 |
| 7 | VideoManip | [2602.09013](https://arxiv.org/abs/2602.09013) | — | [paper-videomanip](../../wiki/entities/paper-videomanip.md) | **本次新建**（通读 v2 全文 + 项目页 + GitHub 核查） |
| 8 | DexImit | [2602.10105](https://arxiv.org/abs/2602.10105) | RSS 2026 | [paper-deximit](../../wiki/entities/paper-deximit.md) | **本次新建**（通读 v1 全文 + 项目页 + GitHub 核查） |
| 9 | XL-VLA | [2603.10158](https://arxiv.org/abs/2603.10158) | CVPR 2026 Highlight | [paper-xl-vla](../../wiki/entities/paper-xl-vla.md) | **本次新建**（通读 v1 全文 + 项目页 + GitHub/HF 核查） |
| 10 | Motus2 | [2608.30237](https://arxiv.org/abs/2608.30237) | — | [paper-motus2](../../wiki/entities/paper-motus2.md) | 已有节点（3/3），复用 |

## 公众号转述与一手核对差异 / 补充

1. **“2026 年全球卖出灵巧手约 2.5 万台”口径核对：** 公开检索显示该数字源自 **IDC（2026-11-09）** 预测报告，其统计口径**不含**机器人厂商向自有整机产品的内部配套出货（非全部出货口径）；相比之下 GGII 对国内含配套等口径的预测值明显更高。引用时须标明口径，不得混作全球总装机量。
2. **工信部 2026 年第 30 号公告（2026-11-16）标准核对：** 公开新闻与标准信息检索确认同批发布并自发布日起实施 5 项行业标准（MIIT/TC8 归口）：
   - `SJ/T 12353—2026`《人形机器人训练场构建技术规范》
   - `SJ/T 12354—2026`《人形机器人训练数据管理要求》（涵盖采集、预处理、标注、质量评价、存储、传输、流通、使用、安全合规、销毁与持续优化全生命周期）
   - `SJ/T 12355—2026`《人形机器人智能化能力分级》
   - `SJ/T 12356—2026`《人形机器人电驱动一体化关节技术规范》（已见于本库 [robot_joint_nvh_test_standards.md](../sites/robot_joint_nvh_test_standards.md)，不含灵巧手小型关节）
   - `SJ/T 12357—2026`《人形机器人与具身智能灵巧手技术规范》
   > 注：工信部官网附件直链本次 `curl` 返回 HTTP 403，尚未取得两项标准的正式全文条款，仅通过公开新闻与标准库摘要交叉核对名称与编号。
3. **Google Scholar 引用次数：** 公众号文内引用次数（截至 2026-12）属动态二手统计，本次不作为论文评价指标写入 wiki 核心结论。
4. **4 篇新建论文的硬件范围补全：**
   - **UniDex**：公众号仅列出真机用到的 3 只手（Inspire / Wuji / Oymotion）；原论文 `UniDex-Dataset` 实际覆盖 **8 只灵巧手**（6–24 主动 DoF），5 任务主基准使用 Inspire 与 Wuji，零样本迁移测试 Inspire → Wuji 与 Oymotion。
   - **VideoManip**：仓库 `hychen-naza/VideoManip` 仅开源 **8 阶段重建管线**，DRO 抓取与 DP3 操作训练/评测尚未发布（公众号未提开源边界）。
   - **DexImit**：仓库 `mujc2021/DexImit-Open` 开源 **15 阶段单目 RGB → 双手轨迹生成管线**，但未包含 DP3 策略训练与真机部署代码；此外论文正文 §III-D 与附录 A.2 的点云噪声参数存在差异（已在实体页注记）。
   - **XL-VLA**：`EmptyBlueBox/DexLatent` 仅开源 **跨手潜空间自编码器 `HandLatent`**（MIT，含 demo 与权重）；完整 VLA 策略训练/部署代码不在该仓，HF 数据集 `GqJiang/XL-VLA` 当前返回 HTTP 401（受限或未公开）。同时原论文 §4.1 正文误将 `PC` 列均值（0.55→0.90）写为全表均值（Table 2 实际总均值为 0.32→0.72）。

## 关联归档

- [UniDex 论文摘录](../papers/unidex_arxiv_2603_22264.md) · [项目页](../sites/unidex.md) · [仓库](../repos/unidex.md)
- [VideoManip 论文摘录](../papers/videomanip_arxiv_2602_09013.md) · [项目页](../sites/videomanip.md) · [仓库](../repos/videomanip.md)
- [DexImit 论文摘录](../papers/deximit_arxiv_2602_10105.md) · [项目页](../sites/deximit.md) · [仓库](../repos/deximit-open.md)
- [XL-VLA 论文摘录](../papers/xl_vla_arxiv_2603_10158.md) · [项目页](../sites/xl-vla.md) · [仓库](../repos/dexlatent.md)
