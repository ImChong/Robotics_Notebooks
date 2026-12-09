# jielirousui/mobile-robot-gripper — Mobile Robot for Multi-Shape Object Handling

- **类型：** repo
- **维护者：** GitHub 用户 jielirousui 及项目合作成员。
- **原文：** [官方仓库](https://github.com/jielirousui/mobile-robot-gripper) · [固定提交](https://github.com/jielirousui/mobile-robot-gripper/tree/410c30e11761315b38d035ef5d22da5971b05021)
- **版本：** `410c30e11761315b38d035ef5d22da5971b05021`，作者提交日期 2026-12-07（UTC+8）。这是交接文档更新，不等同于仓库首发日。
- **通读：** 已完成

## 核对记录

读仓库 README、机械 CAD 索引、机械／电控／视觉交接指南和 CHANGELOG。固件归档的 `User/Task/src/thread_user.c` 建立 PathWrite 线程并调用 `CompetitionMission_Run()`；`User/Task/src/user_modules/competition_mission.c` 维护起始区和阶段状态、等待匹配识别模式的新快照，并在夹爪动作中使用位置和负载反馈。归档内 `cyqm_vision_gongxun-main/code/main.py` 初始化串口与相机，处理模式命令。控制 ZIP 包含项目与既有编译产物；未在 Keil 或真机运行。仓库未见根目录统一许可，不据此推断整包可自由商用或分发。
