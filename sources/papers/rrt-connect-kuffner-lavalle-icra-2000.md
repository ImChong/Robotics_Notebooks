# RRT-Connect: An Efficient Approach to Single-Query Path Planning

- **作者：** James J. Kuffner, Jr.、Steven M. LaValle。
- **原文：** [作者 PDF](https://lavalle.pl/papers/KufLav00.pdf) · [Rice University 存档的 ICRA 版](https://www.clear.rice.edu/comp450/papers/kuffner_lavalle_00.pdf) · [DOI 10.1109/ROBOT.2000.844730](https://doi.org/10.1109/ROBOT.2000.844730)。
- **通读：** 已完成
- **核对范围：** ICRA 2000 七页正文，从单查询问题、图 2/3 的基本 RRT、图 5 交替 EXTEND/CONNECT、§4 概率完备性到 §5 几何与机械臂模型实验、结尾局限。作者版 PDF SHA-256 `ca0e8854972b73ee858896394a1bcf5168570eeb23ce6a227777071203b3cbf6`，其字形映射不可直接提取时以会议版核查。
- **固定代码：** [OMPL 1.7.0，提交 eabb4d0f](https://github.com/ompl/ompl/blob/eabb4d0f825666e4553a2ec0ecb9c7a5a33637dd/src/ompl/geometric/planners/rrt/src/RRTConnect.cpp)。这是现代几何实现，不是论文跑分用代码。静态查看 `solve`、`growTree`、运动检查方向、精确和近似路径分支；未执行。
