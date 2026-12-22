# ROS 2 Actions 的目标状态与取消语义

- **作者与版本：** Geoffrey Biggs、Jacob Perron、Shane Loretz，[Actions 设计说明](https://design.ros2.org/articles/actions.html)，2019-03 撰写，2020-05 修订。
- **核对范围：** 2026-12-22 通读设计文档全文，包括接口定义、目标状态、取消服务、结果缓存、客户端交互示例与方案权衡。
- **通读：** 已完成
- **对应问题：** [机器人语音打断与任务取消](../../wiki/queries/humanoid-voice-interaction-pipeline.md)

客户端为每个目标生成 UUID，服务器为每个接受的目标维护状态。取消服务返回进入取消处理的目标列表。服务端可拒绝请求，接受后仍可能需要清理，所以应按目标 ID 查询最终结果。操作系统的任务状态不能单独证明机械系统已停稳。
