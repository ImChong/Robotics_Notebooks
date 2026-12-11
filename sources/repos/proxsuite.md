# ProxSuite

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** ProxSuite
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/Simple-Robotics/proxsuite
- **入库日期：** 2026-07-30
- **一句话说明：** 提供面向稠密和稀疏二次规划、锥规划的近端求解器，并针对重复求解和机器人实时控制优化接口；可作为全身控制或轨迹优化中需要低延迟热启动的数值组件。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/proxsuite.md`](../../wiki/entities/proxsuite.md)

- **一手来源：** [Simple-Robotics/proxsuite 固定版本](https://github.com/Simple-Robotics/proxsuite/tree/caa1d6292df787e311ab9dbefa44a8817d60b3b5)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。BSD-2-Clause；区分凸 QP、可微 QPLayer 与 README 中的数值基准，不把 QPLayer 说成通用锥规划。时序锁定 Dense ProxQP，不概括稀疏后端。
- **核对路径：** [README.md](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/README.md)、[LICENSE](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/LICENSE)、[examples/python/overview-simple.py](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/examples/python/overview-simple.py)、[examples/python/update_dense_qp_ws_previous_result.py](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/examples/python/update_dense_qp_ws_previous_result.py)、[include/proxsuite/proxqp/dense/wrapper.hpp](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/include/proxsuite/proxqp/dense/wrapper.hpp)、[include/proxsuite/proxqp/dense/solver.hpp](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/include/proxsuite/proxqp/dense/solver.hpp)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [ProxSuite](../../wiki/entities/proxsuite.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
