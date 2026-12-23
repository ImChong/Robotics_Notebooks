# Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion

- **原文：** [arXiv:2612.33213v1](https://arxiv.org/abs/2612.33213v1) · [v1 PDF](https://arxiv.org/pdf/2612.33213v1)
- **版本：** v1，2026-12-20 提交。截至 2026-12-23，arXiv 版本记录仅列 v1。arXiv 标示 DOI 为 10.48550/arXiv.2612.33213，登记待定。
- **项目页 PDF：** [站内 PDF](https://movens-live.github.io/static/movens-live.pdf)和 arXiv 文件不同。已交叉核对首页署名、训练会话数和附录 A.3 的素材隔离说明，实验引用以 arXiv v1 为准。
- **机构：** 浙江大学、宇树科技、蚂蚁集团、北京大学、中国科学院大学
- **核对日期：** 2026-12-23
- **核对范围：** v1 全文主文（§1–6）及附录 A–I，重点复核数据拆分、实现、评价协议和有效分母、基线、附加实验、真机片段、局限与发布条款。
- **通读：** 已完成
- **项目页：** [Movens-Live](../sites/movens-live.md)
- **代码：** [官方仓库归档](../repos/movens-live.md)
- **对 wiki 的映射：** [Movens-Live 论文实体](../../wiki/entities/paper-movens-live.md)

## 作者与署名

按 v1 首页署名顺序，项目页与仓库 README 所列顺序和单位一致。

| 作者 | 论文署名机构 |
|---|---|
| Tinghong Ye（共同一作） | 浙江大学、宇树科技、蚂蚁集团 |
| Wendong Bu（共同一作） | 浙江大学 |
| Xinglei Pang、Zekai Li、Yujin Long | 浙江大学 |
| Zhiyuan Liu | 北京大学 |
| Tao Ma | 中国科学院大学 |
| Juncheng Li（通讯作者）、Jun Xiao、Yueting Zhuang、Siliang Tang | 浙江大学 |

## 原文定位

- §3 与图 2：共用冻结的 Qwen2.5-Omni-3B 前 28 层，各保留独立因果记忆。第 35 层交换当前包的信息，动作状态经词表读出并回写。流匹配预测未来 30 帧，以未执行帧为下一窗的干净前缀，并对接缝施加一、二阶时间差分监督。
- §4、附录 A：论文报告从 359,035 条合成候选里选出 260,197 条会话，分成 258,661 / 512 / 1,024 条。作者报告原实验按素材身份隔离，公开发布版的数据卡另有重叠披露。
- §5 表 2、5、8 和附录 C、D、F：分别定位单模态时序、语音与动作联合输入，以及只含替换请求的中断转场消融。附录 B.3、F.5、表 26 与图 8–9 记录 G1 真机设置和示例，附录 G、H.4、I 明确局限、端到端范围与上游素材许可。
