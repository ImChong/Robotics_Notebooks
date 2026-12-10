# anassinator/ilqr：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/anassinator/ilqr
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `dd3a29db` 核对 `README.rst`、`LICENSE`、`setup.py`、`ilqr/__init__.py`、`ilqr/__version__.py`、`ilqr/controller.py`、`ilqr/autodiff.py`、`ilqr/cost.py`、`ilqr/dynamics.py`、`ilqr/examples/cartpole.py` 与 `ilqr/examples/pendulum.py`
- **通读：** 已完成
- **核对的提交：** `dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9`
- **README：** https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/README.rst
- **维护方短描述：** Iterative Linear Quadratic Regulator with auto-differentiatiable dynamics models
- **核对结论：** 该仓库实现了基于 Yuval Tassa IROS 2012 论文的迭代线性二次调节器（iLQR）及滚动时域控制器（`RecedingHorizonController`），核心逻辑位于 `ilqr/controller.py`。系统支持三种动力学与代价函数导数获取方式：基于 `Theano` 符号图自动微分（`AutoDiffDynamics`/`BatchAutoDiffDynamics`、`AutoDiffCost`/`BatchAutoDiffCost`）、基于 `scipy.optimize.approx_fprime` 的有限差分近似（`FiniteDiffDynamics`/`FiniteDiffCost`）以及解析子类扩展（`Dynamics`/`Cost`、`QRCost`），并可选开启二阶 Hessian 项实现 DDP 风格求解。包版本为 `0.2.0`，依赖 `numpy`、`scipy`、`six` 与 `Theano>=1.0.4`；仓库根目录 `LICENSE` 与 `setup.py` `license` 字段为 GPL-3.0（注：`setup.py` classifiers 列表中仍残留 MIT License 字样）。
- [README.rst](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/README.rst)
- [ilqr/controller.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/controller.py)
- [ilqr/dynamics.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/dynamics.py)
- [ilqr/cost.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/cost.py)
