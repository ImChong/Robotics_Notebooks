# DriveCache 一手资料

- **类型：** paper
- **论文：** [arXiv v2](https://arxiv.org/abs/2608.16354v2) · [HTML](https://arxiv.org/html/2608.16354v2) · [PDF](https://arxiv.org/pdf/2608.16354v2)
- **作者：** Jianchun Yang、Jian Liang、Xianda Guo、Pinhan Fu、Yanlun Peng、Conglang Zhang、Wenke Huang、Mang Ye；武汉大学、长城汽车、南洋理工大学。
- **版本：** v2 2026-12-13；作者注明 AAAI 2027 接收。
- **代码：** [作者仓库](https://github.com/Florian-yang/DriveCache) README 明示实现待发布；不当作可运行源码。
- **核对范围：** v2 正文及方法式 1–12、图 1–6、表 1–4，另对照作者 README 与发布状态。
- **通读：** 已完成

标定只估计复用后的响应，不训练预测器；运行时否决不回滚已经执行的步。Wan2.2 两种主干及 Epona 的结果都在单 H20 测量，不是车载闭环数据。A14B 仅在低噪声专家复用时，表 4 比同计算量下混入高噪声步骤保真度更高。

- [详情](../../wiki/entities/paper-drivecache.md)
