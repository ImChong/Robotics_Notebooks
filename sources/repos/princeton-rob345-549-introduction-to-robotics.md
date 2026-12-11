# Princeton-Introduction-to-Robotics/F2026

- **类型：** repo
- **维护者：** 普林斯顿大学机器人导论课程组
- **固定版本：** [`285cee57535aa8cedfc8966e4f39ffcd5e5dd529`](https://github.com/Princeton-Introduction-to-Robotics/F2026/tree/285cee57535aa8cedfc8966e4f39ffcd5e5dd529)
- **课程主页：** https://irom-lab.princeton.edu/intro-to-robotics/
- **许可：** [仓库 MIT](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/LICENSE)，不从仓库许可推断站外材料许可。
- **源码：** [Lab 2](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/Lab2.ipynb) · [Lab 8](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/Lab8.ipynb) · [期末项目](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/FinalProject/README.md) · [数据加载](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/FinalProject/dataloader.py)
- **映射：** [知识详情](../../wiki/entities/course-princeton-rob345-549-introduction-to-robotics.md) · [课程归档](../courses/princeton-rob345-549-introduction-to-robotics.md)

期末项目 `split_trials` 按回合拆分，避免相邻帧泄漏；训练验证通过 `create_dataloaders` 分开构建，验证继承训练统计。线上 `preprocess_frame` 对接相同裁剪、尺寸和颜色顺序。课程团队的 38 条示范不在仓库，未验证外部下载包、硬件或模型。
