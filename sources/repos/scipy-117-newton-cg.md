# SciPy 1.17.0 Newton–CG 源码核对

- **官方文档与代码：** [Newton–CG 选项](https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-newtoncg.html) · [SciPy v1.17.0 _optimize.py](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_optimize.py) · [minimize 分派](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_minimize.py)。
- **通读：** 已完成
- **范围：** 官方 v1.17.0 本地安装的 `_minimize_newtoncg`、`approx_fhess_p`、`_line_search_wolfe12`及相应 `minimize` 分派；`_optimize.py` SHA-256 `041a1807ccaa68115c93b07bed497d25c294a7d730ce5a7cb1f21fc5a185fa61`。
- **实现细节：** 必须提供 Jacobian；内层以 L1 梯度量级设残差门限，探测曲率后可截断。首次负曲率时为缩放负梯度；近零正曲率另行截断。线搜索失败与迭代上限有独立退出状态。未运行上游训练、仿真或真机。
