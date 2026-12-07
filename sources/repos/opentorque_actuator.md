# OpenTorque-Actuator

> 来源归档

- **通读：** 已完成
- **本次通读范围（2026-12-07）：** [官方项目说明全文](https://github.com/G-Levine/OpenTorque-Actuator/blob/412762e9a4ca424564d3ebed882db95ef4b22ed9/README.md)、[作者项目详情及迭代日志](https://hackaday.io/project/159404-opentorque-actuator)，另核对固定版本的 BOM、打印说明与 LICENSE；未装配。
- **标题：** OpenTorque Actuator
- **类型：** repo
- **作者：** G-Levine
- **链接：** https://github.com/G-Levine/OpenTorque-Actuator
- **项目页：** https://hackaday.io/project/159404-opentorque-actuator
- **许可：** CC BY-SA 4.0（仓库 LICENSE 与作者项目页一致）
- **星标（截至 2026-07-25）：** ~424
- **入库日期：** 2026-07-25
- **一句话说明：** 经典开源准直驱关节：大尺寸外转子航模电机 + 8:1 行星减速 + 外置 ODrive + 编码器 + 3D 打印结构。
- **开源状态：** **已开源**
- **沉淀到 wiki：** [opentorque-actuator](../../wiki/entities/opentorque-actuator.md)

---

## 设计思路

- 高扭矩密度电机 + 低减速比传动 + 电流力矩控制（接近早期 Cassie / MIT Cheetah 类叙事）。
- 适合快速做出实验样机与理解 QDD；体积、重量、轴承与抗冲击通常达不到成熟人形要求。

## 对 wiki 的映射

- [OpenTorque Actuator](../../wiki/entities/opentorque-actuator.md)
- [开源 QDD 执行器项目对比](../../wiki/comparisons/open-source-qdd-actuator-projects.md)

## 固定版本的一手资料复核（2026-12-07）

BOM 有 RA8008 交叉滚子轴承、AS5048A 编码器与航模无刷电机；STEP 和打印说明明确列出太阳轮、行星轮，非同步带。项目作者注明 v2 为 8:1、80 Nm 为理论峰值、公布版使用被动散热；旧版 Hackaday 装配说明不可替代固定版本打印说明。
