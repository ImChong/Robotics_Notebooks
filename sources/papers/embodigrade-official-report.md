# EmbodiGrade · 官方报告

- **标题：** EmbodiGrade: Benchmarking Embodied Generalization from Lab Skills to Real-World Works
- **作者：** Heqing Yang、Yang Yi、Zitong Bai、Xuanyu Yin、Fengjiao Chen、Zhe Tang、Qi Lv、Minzhe Niu、Ziwen Wang、Xuezhi Cao、Linjiang Huang、Si Liu
- **机构：** 美团（LongCat）、北京航空航天大学
- **原文：** [官方 PDF，固定 Git 提交](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/assets/EmbodiGrade.pdf)；[项目页](https://meituan-longcat.github.io/EmbodiGrade/)
- **版本：** 2026 年作者报告，41 页；未确认 arXiv 编号。PDF SHA-256 `188c45f89ca821fd5854695b0e1e7b80df715d63189060c4617b1d2181ce13d0`。
- **核对范围：** PDF 主文 1–6 节、随文附录 A–C 含任务样例、真机分组、训练/评测协议、公式、统计区间、安全规则和定性回放；对照官方项目页和仓库对当前公开范围的说明。
- **通读：** 已完成
- **主节点：** [EmbodiGrade](../../wiki/entities/paper-embodigrade.md)

| 原文定位 | 证据 |
| --- | --- |
| §3 / 图 3 / 附录 A | O*NET 工作分类、RoboSyth 特权生成与独立回放、成对单变量；少样本的 578 项包含 568 个 Lab 与 10 个 Real 桌面工作任务。 |
| §4.1 / 表 2 / 附录 B.5–6、C.3 | 110 任务主表、工具边界、成功结算和 1,210 回合安全统计；附录 C.3 另有老版 100 项结果，不混报。 |
| §4.2 / 表 3–6、S7–S9、S12–S15 | 少样本三 seed、多维泛化、配对 bootstrap、真机样本口径和失败方式。 |
| §5 / 表 7–10、图 10–14 | 固定暖启动动作头的预训练与数据筛选消融；20,000 小时不是基准公开数据量。 |
