# TTT-Drive | Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction

- **类型：** 论文
- **版本：** arXiv:2612.04347v1；2026-12-02
- **作者：** Duochao Shi、Weijie Wang、Donny Y. Chen、Huanyi Zheng、Jia-Wang Bian、Bohan Zhuang、Hao Chen、Chunhua Shen
- **机构：** 浙江大学 CAD&CG 国家重点实验室、莫纳什大学、南洋理工大学
- **原文：** [arXiv HTML](https://arxiv.org/html/2612.04347v1) · [PDF](https://arxiv.org/pdf/2612.04347v1)
- **题录交叉核对：** [arXiv 版本记录](https://arxiv.org/abs/2612.04347) · [Hugging Face Papers](https://huggingface.co/papers/2612.04347)
- **项目页：** <https://aim-uofa.github.io/TTT-Drive/> · [归档](../sites/ttt-drive.md)
- **代码：** <https://github.com/aim-uofa/TTT-Drive>（占位） · [发布状态](../repos/ttt-drive.md)
- **核对范围：** 2026-12-23 核对 v1 全文 20 页，覆盖正文 §1–5、表 1–6、图 2 和 6，以及附录 A–D、算法 1、表 A–B 和图 C。四个入口的题名与作者顺序一致。按论文首页与项目页，Donny Y. Chen 属莫纳什大学，Jia-Wang Bian 属南洋理工大学，其余六位属浙江大学 CAD&CG 国家重点实验室。
- **通读：** 已完成

## 原文核对

- 第 3 节与附录 B.2：同刻多视图交换证据。每个 TTT 层汇总全部源 token 的关联更新并写入一次，源视图射线查询读取适配后的快权重，解码器保留每个高斯的源像素与时间。
- 第 4 节：nuScenes 700/150 标准分割，2–16 秒四档；Waymo 和 Argoverse 2 用 2 秒协议测试不微调泛化。
- 附录 B：估计支路用 YOLO11x 和双向 RAFT 对应，结合同步标定相机与重建点，求实例三维平移。包含该线索构建的 8 秒协议报告 37.9 ms/输出视角，GT Cues 为 20.6 ms，口径不可混用。
- 附录 C 的长片段视频用软重置控制跨块记忆漂移。该配置仅用于长时段演示及相应的图 C。

对 wiki 的映射：[TTT-Drive](../../wiki/entities/paper-ttt-drive.md)。
