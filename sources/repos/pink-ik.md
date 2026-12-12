# Pink

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** Pink
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/stephane-caron/pink
- **入库日期：** 2026-07-30
- **一句话说明：** 在Pinocchio运动学之上提供轻量级任务空间逆运动学，用加权任务和关节限制求广义速度；适合交互式姿态生成、重定向原型和控制前处理，代码结构便于增加自定义任务。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/pink-ik.md`](../../wiki/entities/pink-ik.md)

- **一手来源：** [pink-kinematics/pink 固定版本](https://github.com/pink-kinematics/pink/tree/2c333161fc260de93fb7be1dd8d6519d2ecc2df2)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。Apache-2.0。README 的任务残差、安装/API、局部方法与示例均核对；历史 stephane-caron 入口重定向到同一个仓库。
- **核对路径：** [README.md](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/README.md)、[LICENSE](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/LICENSE)、[examples/arm_ur5.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/examples/arm_ur5.py)、[pink/solve_ik.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/solve_ik.py)、[pink/configuration.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/configuration.py)、[pink/tasks/frame_task.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/tasks/frame_task.py)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [Pink](../../wiki/entities/pink-ik.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
