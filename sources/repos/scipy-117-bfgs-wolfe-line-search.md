# SciPy 1.17.0 — BFGS and strong Wolfe line search

- **官方文档：** [minimize BFGS](https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-bfgs.html) · [line_search](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.line_search.html)。
- **通读：** 已完成
- **对应源码：** 官方版本 v1.17.0 的 [优化入口](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_minimize.py)、[BFGS 优化循环](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_optimize.py#L1345)、[线搜索](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_linesearch.py#L186)。核对本地同版安装文件；`_optimize.py` SHA-256 `041a1807ccaa68115c93b07bed497d25c294a7d730ce5a7cb1f21fc5a185fa61`，`_linesearch.py` SHA-256 `e337e3257bf42bf2076049af9194920dafd39482dc37a5a83a75ba9bebb5620f`。
- **范围：** `_minimize_bfgs`、`_line_search_wolfe12`、Wolfe-1 与 Wolfe-2 包装、强 Wolfe 标量回路；未运行求解器、仿真或硬件。`minimize(method='BFGS')` 不等于独立的 [BFGS 更新策略类](https://github.com/scipy/scipy/blob/v1.17.0/scipy/optimize/_hessian_update_strategy.py#L285)，也不是 L-BFGS-B。
