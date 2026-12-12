# SciPy 1.17.0 sparse.linalg.cg

- **官方文档：** [v1.17.0 cg](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.sparse.linalg.cg.html)。
- **对应源码：** [v1.17.0 iterative.py](https://github.com/scipy/scipy/blob/v1.17.0/scipy/sparse/linalg/_isolve/iterative.py) 的 `cg()`；核对的官方 1.17.0 安装文件 `iterative.py` SHA-256 `f9d7ace03295000d7b1a76dd12229208908a59140b741669e961b69733110e8f`。
- **通读：** 已完成
- **范围：** API 条目及对应函数从系统构造、容差到退出。循环先检查递推残差，再应用逆预条件、矩阵向量积、更新、可选回调；不把底层矩阵参数的 SPD 性质当作函数自动认证。未执行机器人或仿真任务。
