# Awaken-Human-Sim 仿真遥操作发布

- **类型：** dataset
- **作者：** EngineAI
- **数据集：** <https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim>
- **版本：** [c6f1f69072078eab6dd536bbe0535865dd3d7a6f](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim/tree/c6f1f69072078eab6dd536bbe0535865dd3d7a6f)，公开非 gated，11 文件
- **许可：** EngineAI Awaken-Human-Sim Dataset Research License v1.0，仅非商用研究及教学，限制再分发，公开训练模型或论文/会议展示数据截图视频须先获书面许可；聚合结果及方法可发布。模型版权另行核对。
- **核验日期：** 2026-12-26
- **核对范围：** 固定版 README、英文 LICENSE、lerobot_info.json 全部字段、Hub file tree 与 LFS metadata；未下载完整3.80 GB数据、未训练模型、未接受额外授权条件。
- **通读：** 已完成

发布 1,795 episodes（训练1,615/868,902 frames、测试180/99,950 frames）总968,852 帧，30 Hz 约8h58min；双目 224×224 AV1，3,590 个视频。18 sample 列是 viewer 示例非全量；3,801,199,736 B 压缩包 LFS SHA256 c4677d796f2fb4da557af297c32d5bd45e497a9e4a2b1611d8ea5c37be8010a6（元数据，不是本地校验）。

57D schema 观测/目标：29关节(rad)，五个移动命令 (vx,vy,yaw rate,delta height,delta pitch)，14手指角，双手命令(0/1)，世界根位置xyz、wxyz四元数；数据状态测量含夹爪命令并非全量实测。1199 SimLab5.1 GMR目标、596 SimLab6.2执行参考；50Hz native、60Hz capture、30Hz export，按实际相机时戳对齐连续数值线性插值、四元数最短弧 SLERP、夹爪 ZOH，最大 gap42ms，边沿截断非外推；action 手命令对齐后移至下一输出帧，末帧重复。next.done 标记 clip 边界而非成功。60 个不同指令不等同62评分阶段（指令复用），18 benchmark tasks。

数据可做离线模仿学习与评估；源轨迹按 episode 拆分，但同一采集 session 可跨 split；不能把这一划分当成场景独立或真机验证。
