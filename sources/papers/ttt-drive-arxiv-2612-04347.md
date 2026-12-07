# TTT-Drive | Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction

- **类型：** 论文
- **版本：** arXiv:2612.04347v1；2026-12-02
- **作者：** Duochao Shi、Weijie Wang、Donny Y. Chen、Huanyi Zheng、Jia-Wang Bian、Bohan Zhuang、Hao Chen、Chunhua Shen
- **机构：** 浙江大学 CAD&CG 国家重点实验室、莫纳什大学、南洋理工大学
- **原文：** [arXiv HTML](https://arxiv.org/html/2612.04347v1) · [PDF](https://arxiv.org/pdf/2612.04347v1)
- **项目页：** <https://aim-uofa.github.io/TTT-Drive/> · [归档](../sites/ttt-drive.md)
- **代码：** <https://github.com/aim-uofa/TTT-Drive>（占位） · [发布状态](../repos/ttt-drive.md)
- **核对范围：** v1 正文 §1–5、表 1–6、图 2 和 6；附录快权重读写、运动线索、表 B 效率与软重置长片段演示。
- **通读：** 已完成

## 原文核对

- 第 3 节：同刻多视图交换证据，源观察写入快权重，查询读出高斯；动态成分按对象位移传播。
- 第 4 节：nuScenes 700/150 标准分割，2–16 秒四档；Waymo 和 Argoverse 2 用 2 秒协议测试不微调泛化。
- 附录 B：估计支路用 YOLO11x 和双向 RAFT 对应，结合同步标定相机与重建点，求实例三维平移。包含该线索构建的 8 秒协议报告 37.9 ms/输出视角，GT Cues 为 20.6 ms，口径不可混用。
- 附录长片段演示采用软重置处理分布外记忆漂移，同主协议的 16 秒定量结果区分。作者项目仓仍待发布训练/推理程序与检查点。

对 wiki 的映射：[TTT-Drive](../../wiki/entities/paper-ttt-drive.md)。
