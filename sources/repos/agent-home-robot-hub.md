# Agent Home Robot Hub

- **标题：** Agent Home Robot Hub · sensor-onboarding / Embodied Feedback Harness
- **类型：** repo
- **代码：** <https://github.com/ianhequn/agent-home-robot-hub>
- **项目页：** [Sensor Onboarding](../sites/agent-home-robot-hub-sensor-onboarding.md)
- **版本：** [317ba1f](https://github.com/ianhequn/agent-home-robot-hub/tree/317ba1f4df54d88b0ba0bc96931352c52a0c4afe)
- **许可：** MIT
- **入库日期：** 2026-12-01
- **核对范围：** 根目录 README、项目现状、Core Edition 手册、Skill 与可随 Skill 分发的观测契约，以及 Python CLI、校验器、合成样例与测试。
- **通读：** 已完成
- **沉淀到 wiki：** [Agent Home Robot Hub](../../wiki/entities/agent-home-robot-hub.md)

仓库把传感器接入分成可导入的审查流程与独立的 Python 检查器。发布内容包含 MIT 源码和合成示例，合成样例不是实采数据集。安装 Skill 不会同时安装检查器。元数据契约识别五种传感器类型标签，但 ROS 2 桥、bag 导出、TF 查询与实物验证仍属于后续工作。
