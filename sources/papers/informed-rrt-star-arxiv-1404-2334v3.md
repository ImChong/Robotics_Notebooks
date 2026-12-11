# Informed RRT*: Optimal Sampling-based Path Planning Focused via Direct Sampling of an Admissible Ellipsoidal Heuristic

- **类型：** IROS 2014 论文
- **作者：** Jonathan D. Gammell、Siddhartha S. Srinivasa、Timothy D. Barfoot。
- **原文：** [arXiv:1404.2334v3，8 页](https://arxiv.org/pdf/1404.2334v3)；[作者项目记录](https://robotic-esp.com/papers/gammell_iros14)；[出版 DOI](https://doi.org/10.1109/IROS.2014.6942976)。
- **通读：** 已完成
- **核对范围：** §§I–VII、算法 1–2、图 1–11；核对欧氏距离下界、单位球映射、可改进子集与剪枝、线性收敛的无障碍/重连半径前提，以及随机地图收敛评测的 60 秒与每变体 100 次配对运行。
- **源码核对：** [OMPL 1.7.0 固定提交](https://github.com/ompl/ompl/tree/eabb4d0f825666e4553a2ec0ecb9c7a5a33637dd)，读作者署名的 `InformedRRTstar.cpp` 配置、`RRTstar.cpp` 的求解/采样/剪枝入口及 `PathLengthDirectInfSampler.cpp` 分支。OMPL 在几何子集相对较大时也可从规划域采样再过滤；这不是论文原实验可执行快照，本次未运行。
