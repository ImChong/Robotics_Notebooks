# Berkeley Autonomous Race Car（barc）

> 来源归档

- **标题：** Berkeley Autonomous Race Car（BARC）
- **类型：** repo
- **来源：** MPC-Berkeley / UC Berkeley
- **链接：** https://github.com/MPC-Berkeley/barc
- **项目页：** http://www.barc-project.com/ → [`sources/sites/barc_project_com.md`](../sites/barc_project_com.md)
- **Stars：** ~227（2026-08-23）
- **许可证：** MIT
- **核对范围：** 官方仓库 `README.md`、`workspace/src/barc/src/{control,estimation}` 实车/仿真控制与 EKF 节点目录核对，结合 Rosolia & Borrelli LMPC 原论文核验
- **通读：** 已完成
- **入库日期：** 2026-08-23
- **一句话说明：** 1/10 RC 自主赛车全栈开源平台：ROS 控制、Arduino 执行器接口、CAD/BOM、MATLAB 后处理与 Dator 云数据；目标漂移、换道与避障等极限机动。
- **代码：** https://github.com/MPC-Berkeley/barc（**已开源**）
- **沉淀到 wiki：** 是 → [`wiki/entities/barc.md`](../../wiki/entities/barc.md)

---

## 仓结构要点

| 目录 | 内容 |
|------|------|
| `workspace/` | ROS 包与车载控制源码 |
| `arduino/` | ESC/舵机指令与编码器、超声采集 |
| `CAD/` | 底盘与传感器支架加工文件 |
| `Dator/` | 云机器人数据记录服务 |
| `docs/` | 机械/电气/软件与车辆模型说明 |

---

## 关联

- 项目站：[`barc_project_com.md`](../sites/barc_project_com.md)
- 景观：[`racing_drift_rl_open_source_landscape.md`](../papers/racing_drift_rl_open_source_landscape.md)
