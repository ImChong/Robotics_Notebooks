# Giant Swing 官方项目页

- **网址：** <https://ayumuiwa.github.io/giant-swing/>
- **论文：** <https://doi.org/10.1002/adrr.202600008>
- **机构：** 东京大学（The University of Tokyo），JSK Robotics Laboratory
- **视频：** <https://youtu.be/XTHxq5QIg0E>；页面另嵌 `assets/video/giant_swing_video-compressed.mp4` 与 `giant-swing-graph-compressed.mp4`。
- **代码：** 项目页只有 Paper Link 与 YouTube；未列大回环控制代码、权重或数据集。基础开源双足项目为 [haraduka/mevita](https://github.com/haraduka/mevita)，不可冒充本论文代码。
- **核对范围：** 2026-12-25 官方网页完整正文、作者、训练与控制流程、实验/消融表、视频链接和七张图（目标动作、学习流程、机械能、建模、控制系统、AS/CR 实测曲线）；未逐帧独立视频统计。核对 MEVITA 原始项目页和基础仓库 `c32976a31d150a333b9b1fbab456c0b8f5822cdc` 的 README、LICENSE、71 项文件树、`scripts/mevita_main.py`、`parameters.py`、`mevita_utils.py` 与 `models/policy.pt` 文件名；MIT 代码仅对应基础双足发布。未下载或运行基础权重。
- **通读：** 已完成

基础仓库 `mevita_main.py` 的状态机是 STANDBY/STANDUP/WALK，`get_policy_observation` 含行走指令和站立标志，按源码各组 3+3+3+10+10+1=30D；`parameters.py` 使用 hip/knee/ankle 名称和不同 PD 增益。WALK 安全逻辑在机身倾倒时停止控制，不能将其用于全周旋转。故基础仓的走路策略、ROS/CAN/MuJoCo 入口不等于本论文 AS/CR 训练或部署实现。

- [正式论文归档](../papers/iwata_giant_swing_adrr_202600008.md)
- [知识节点](../../wiki/entities/paper-giant-swing-dual-arm-robot.md)
