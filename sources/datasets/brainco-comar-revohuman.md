# BrainCo CoMaR RevoHuman 官方数据卡与格式规范

- **类型：** dataset
- **机构：** 强脑科技（BrainCo）
- **原文：** [Hugging Face 数据集](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman)
- **固定版本：** [README](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman/blob/a7cfe4e2ec73988cba0d1c50654521b5771dbf10/README.md) · [FORMAT](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman/blob/a7cfe4e2ec73988cba0d1c50654521b5771dbf10/FORMAT.md)
- **数据索引：** [episodes.parquet](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman/resolve/a7cfe4e2ec73988cba0d1c50654521b5771dbf10/revohuman/episodes.parquet)
- **关联报告：** [Contact Map Representation / RevoHuman](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report)
- **许可：** CC BY 4.0（数据卡明确覆盖 repo 全部数据、手/头部模型与各 MCAP 附件）
- **核验日期：** 2026-12-25
- **核对范围：** 通读官方 README（含任务列表、采集、数据结构、坐标、时钟、关节/触点、三层语义标注、读取代码、许可）与 FORMAT.md（含消息定义和 JSON/vocab schema）；核对 HF API 文件树、datasets-server 的 split/size、固定版本 Parquet 全索引、press_cap_onto_pen/episode_000000 的 JSON 与 vocab 及 MCAP 首尾 range；没有下载或解码全量 MCAP、视频，没有训练或真机验证。
- **通读：** 已完成

## 核查证据

快照 a7cfe4e2ec73988cba0d1c50654521b5771dbf10（2026-12-25 10:29 UTC）：公开、非 gated。数据卡宣传图及任务表仍称 119 个任务、上传约 100 小时；实际文件树 125 个任务各一预览，15,675 个 MCAP 与 15,675 个同名 JSON；固定版本 Parquet 14 列、15,675 行、125 个 task，时长字段累加约 102.38 小时，MCAP 字节数累加约 2.614 TB（十进制），中位文件 126.59 MB。确证索引 MCAP / JSON 路径全部在树中、MCAP 路径无重复。3,490 行 needs_review=true（22.26%），表示自动流程检查标记，不等于任务失败；success 列是任务级文字判据，不是独立成功标签。

HF datasets-server 返回 default/train 125 行（2 列视频预览），episodes/train 15,675 行（14 列元数据），default 的实际 feature 为 video (Video) + label (ClassLabel)，两者不是独立轨迹相加。episodes 不是已切分的训练/测试 benchmark，也不是压缩设备级原始流。README 说明官方读取例程使用 mcap、mcap-ros2-support、DecoderFactory 按 topic 遍历同步数据，不是训练脚本。

手部 42 关节角（21/手）200 Hz、482 点独立力标量（241/手）约 215 Hz，双鱼眼 1920×1200/眼 H.264 30 Hz、双腕 JPEG 640×480 30 Hz、三 Vive tracker 位姿 125 Hz、IMU 250 Hz。格式 v6、21 topics、8 个嵌入式消息定义、附件手模型 41f875bf；无关节速度/力矩字段。左右手按 name 索引，触觉映射按零关节位姿掌链接坐标（mm），由 FK 转到所需参考系；力值单位 N，不是密集剪切力向量。时间配对按 header.stamp，不按帧号；腕相机 30.3 ms rolling shutter 与实际曝光中心最多约 15 ms 偏移，整集跨 episode world 不可直接混合。

JSON 与 Parquet 对照样本 press_cap_onto_pen/episode_000000：12.099 s、364 左头部帧、6 段、needs_review=false，最后 other 为任务后静止，末尾标注 12.1 s 与 duration 12.099 s 的 1 ms 差需要容差。MCAP 首尾 HTTP 206 核对长度 79,327,992 B、MCAP magic/profile ros2；另以 HTTP 206 读取约 51.1 KB summary，确认 21 channels、8 schemas、48 attachments、2 metadata、33,966 条消息；左/右触觉 2,607/2,600、关节 2,418、双头相机各 364、左右腕 364/363 条，覆盖 12.1112 s（容器总时间不同于标注左头视频时轴）。文件 SHA256 只从标注与索引交叉核对，未读取全文重新计算。独立读取标注与索引不是执行控制或复现任务。

- [知识页](../../wiki/entities/dataset-brainco-comar-revohuman.md)
