# ARTiS（arXiv:2609.03362）

- **核对范围：** [arXiv:2609.03362v2 全文](https://arxiv.org/pdf/2609.03362v2)（PDF 20 页）；§§ I–VI、表 I–IX 与随 PDF 提供的补充实验，重点核对 §VI 对握持、使用、教学的区分。
- **通读：** 已完成

**复核要点：** v2 补充的 YCB 实验只验证取得稳定抓握并抬升部分物体；作者明确没有评估 YCB 物件的广泛功能性工具使用。拆解场景里，工具的握持、沿工作方向传力和完成拆解三个条件应分别验收，不把静态抬起直接写成可用该工具进行拆解。


> 来源归档（ingest）

- **标题：** ARTiS: An Adaptive Robotic Gripper for Enhanced Tool Manipulation in Disassembly Applications
- **简称：** ARTiS
- **类型：** paper / gripper / hardware / disassembly / tool-use
- **arXiv：** <https://arxiv.org/abs/2609.03362>
- **PDF：** <https://arxiv.org/pdf/2609.03362>
- **项目页：** <https://romanmykhailyshyn.github.io/artis/> — 归档见 [`sources/sites/artis.md`](../sites/artis.md)
- **代码/CAD：** <https://github.com/RomanMykhailyshyn/artis> — 归档见 [`sources/repos/romanmykhailyshyn-artis.md`](../repos/romanmykhailyshyn-artis.md)
- **机构：** 大阪大学（The University of Osaka）、产业技术综合研究所（AIST）
- **会议：** 录用 TASE
- **入库日期：** 2026-09-04
- **索引来源：** [具身智能小站 9 篇盘点](../blogs/wechat_embodied_station_9_papers_open_source_2026-09-04.md)
- **一句话说明：** 三指自适应拆解夹爪：掌部 active jamming + 指尖 fin-ray，把软适应与硬承载放进同一 7-DoF 设计。

## 开源状态（步骤 2.5，2026-09-04）

| 组件 | 状态 |
|------|------|
| 项目页 | 已上线：Hardware Tutorial / Purchase List / CAD / Code 入口 |
| GitHub | `master` 为站点镜像（`index.html`、`CAD.html`、`hardware.html`、`purchase_list.html`），**不是** 控制固件仓 |

**结论：部分开源** — 可按项目页做机械复现；控制栈未见独立可运行仓库。

## 核心摘录

### 摘录 1：工具使用

- 用螺丝刀、锤子、钻等传统拆解工具评顺应性、耐久性与功能多样性。
- 能在工具使用后保持接触；电动工具振动仍是后续改进点。

**对 wiki 的映射：** [paper-artis-gripper](../../wiki/entities/paper-artis-gripper.md)

## 当前提炼状态

- [x] 项目页与仓库核查（2026-09-04）
- [x] wiki 映射：`wiki/entities/paper-artis-gripper.md`
