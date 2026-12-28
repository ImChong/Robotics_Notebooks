# iPlanner 官方代码

- **类型：** repo
- **链接：** [ETH leggedrobotics/iPlanner](https://github.com/leggedrobotics/iPlanner) · [SAIR](https://github.com/sair-lab/iPlanner)
- **固定版本：** [ETH 4a8d823f](https://github.com/leggedrobotics/iPlanner/tree/4a8d823ff9d09c3f626b727e7e00484b38f80d49)；[SAIR 53c53c24](https://github.com/sair-lab/iPlanner/tree/53c53c245a63b320b67180c044d40e145f47f0b0)
- **许可：** MIT，两个根 LICENSE blob 一致。
- **核对范围：** ETH README、INSTALL、LICENSE、实际 planner_net.py、traj_opt.py、traj_cost.py 全文，ip_algo、ROS node、vehicle_sim 配置及训练 MapObsLoss 关键入口；两仓固定树清单和 blob 对比。三个独立下载的核心 Python 文件 AST 解析通过；未安装 PyTorch/PyPose/ROS，未执行真实计算图。
- **通读：** 已完成

ETH 和 SAIR 的 ip_algo、planner_net、traj_cost、traj_opt、iplanner_node blob 完全相同，training_run 与 README 不同；SAIR 另有 sync.yml。因此是同一论文实现的两个版本，不是两个独立项目。ROS node 调用 plan，返回关键点/插值路径/fear 后发布 Path；训练 MapObsLoss 将地图代价与 BCE 加和再反传。当前实现 Hermite 样条、log 终点代价、地面高度项、有前视距离的 fear 标签与论文抽象公式有差异。vehicle_sim.yaml 15Hz；README 明确外部预训练权重未经真机数据适配，权重与训练数据需外部获取，未核查二进制。launch 可接外部跟踪器。不能将静态源码核查当作部署成功。

- **对 wiki 的映射：** [iPlanner](../../wiki/entities/paper-iplanner.md)

独立算术验证：固定源码 traj_opt.py 的 h_poly 系数由 AST 提取，端点函数值及一阶导数 4/4 断言通过；不是 PyTorch 或 ROS 推理测试。
