# BrainCo Teleop RevoTron 官方数据卡

- **类型：** dataset
- **机构：** 强脑科技（BrainCo）
- **原文：** [Hugging Face 数据集](https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron)
- **固定版本：** [README @ 5d283dad](https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron/blob/5d283dad4ffad0a2862bbece34e2c6352874f99e/README.md)
- **样本索引：** [samples.csv](https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron/resolve/5d283dad4ffad0a2862bbece34e2c6352874f99e/samples.csv)
- **关联报告：** [Contact Map Representation / RevoHuman](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report)
- **许可：** CC BY-NC 4.0（非商业，需适当署名）
- **核验日期：** 2026-12-25
- **核对范围：** 通读 README 完整任务表、采集平台、数据流、质量控制、目录、许可；核对 HF 文件树、datasets-server 的 split/size、固定版本 samples.csv 全表以及 apple/apple.mcap 首尾 range。未下载全部 MCAP 或视频、未训练/执行真机。
- **通读：** 已完成

## 核查证据

固定提交 5d283dad4ffad0a2862bbece34e2c6352874f99e（2026-12-24 07:06 UTC），公开非 gated。三台 RevoTron 固定底座双臂平台，每臂 7 DoF、每 Revo3 手 21 关节。作者报告 83 个任务/13,694 个筛选 episode、101.0 h、目标 4.25 TB（持续上传）。文件树该快照实际 13,694 个 episodes/*.mcap，另有 83 个任务代表 MCAP 与 83 个预览视频；不能把 83 个样本当成全部轨迹，也不能把代表本与原轨迹相加后宣称净新增示范。HF default/train 83 行（2 列），实际 feature 为 video (Video) 与 label (ClassLabel)，没有独立 test split。samples.csv 实际 83 行、8 列（任务、类别、机器、日期、时长、大小、MCAP 路径、预览路径），全路径均在树中；代表样本按 CSV 合计 0.718 h / 30.59 GB，不能从这份 CSV 重算全部 101h。

官方记录流：三个 JPEG RGB 30 Hz（头 1280×720、双腕 640×480）；双臂关节与动态关节状态、测量末端位姿 200 Hz；双臂目标末端位姿 60 Hz，MIT arm/hand commands 60 Hz（早期部分 200 Hz）；每手 21 关节与动态关节状态 200 Hz；可选主动头关节 100 Hz。MIT 手命令包含 position、velocity、effort、kp、kd；不将目标等同实测，不能由现有记录流假设与 RevoHuman 241 点触觉通道相配。部分流实际频率低于标称，468 个头部时钟偏置的 episode 做了 Header.stamp = log_time - 18 ms 对齐，保留 log_time；跨相机配对用 Header.stamp。官方质量筛选为自动 MCAP 完整性/运动检查和分层 VLM 抽检，而非逐条人工验收。

样本 apple/apple.mcap 的 samples.csv 指定 RevoTron 2，2026-09-30，18.6s，223,703,003 B；HTTP 206 首尾 range 证实文件长度、MCAP magic/profile ros2。进一步读取约 82.3 KB summary：19 个有消息的通道（存在额外注册的 /task/label_event 无计数），6 个使用中的 schema、45,201 条消息，覆盖 18.5806 s；头、左右腕视频 558/553/542，左臂和左手关节各 3,710，左右手命令 1,014/1,059，双臂目标各 1,116；未见触觉消息。未读取全文及验证 CRC，没有开放的独立训练、策略权重、评测协议；Foxglove、mcap 或 rosbags 是通用读入工具。

- [知识页](../../wiki/entities/dataset-brainco-teleop-revotron.md)
