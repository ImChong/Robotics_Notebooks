# Phoenix：学习场景结构表征以提升世界–动作模型的泛化

- **标题：** Phoenix: Learning Scene Structure Representations for Generalizable World-Action Models
- **类型：** paper / arXiv preprint
- **论文：** <https://arxiv.org/abs/2611.24938v2>｜[PDF](https://arxiv.org/pdf/2611.24938v2)｜[HTML](https://arxiv.org/html/2611.24938v2)
- **作者：** Yupeng Zheng、Chaoyue Li、Linbo Wang、Xiang Li、Yuhang Zheng、Xiaotong Su、Songen Gu、Yichen Zhang、Zebin Xing、Shuai Tian、Jingxiang Guo、Jing Li、Zhiyong Zhao、Zhongpu Xia、Qichao Zhang、Haoran Li、Shuicheng Yan、Dongbin Zhao
- **机构：** 中国科学院自动化研究所、无界动力（Anyverse Dynamics）、清华大学、新加坡国立大学、复旦大学
- **日期：** 2026-11-18 首发，2026-11-20 修订 v2
- **入库日期：** 2026-11-29
- **项目：** [项目页归档](../sites/phoenix-mwa.md)
- **源码：** [代码归档](../repos/anyverse-dynamics-phoenix-mwa.md)
- **核对范围：** 论文 v2 PDF 正文 §§1–5；附录 A–F 的基准协议和任务级结果、表征探针与视频窗口、网络和双教师蒸馏、训练/执行设定、数据与动作对齐。与官方项目页及公开仓库各分支交叉核查。
- **通读：** 已完成
- **沉淀到 wiki：** [Phoenix-MWA](../../wiki/entities/paper-phoenix-mwa.md)

## 原文定位

- §3、附录 D：几何/时空蒸馏、保留首帧的因果压缩、96 通道视觉和 80 维控制接口。
- 表 1–5、S1–S5：不同后训练基准的成功率、冻结表征探针、独立的结构/压缩消融；具体子项不要混用。
- 图 4–5、表 6：预训练扩量与少示范适配是两种实验；未来视频质量在匹配的窗口上计量。
- 附录 E、表 S11 与图 S7：冻结的模块、各基准动作执行步数、原始池和过滤后的表征训练池，及其中机器人示范子集的范围。
