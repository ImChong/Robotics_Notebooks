# WildTrack3D-2M 数据

- **类型：** dataset
- **原文：** https://huggingface.co/datasets/weikaih/WildTrack3D-2M
- **固定版本：** fa487ce5918fbed9e4439868c327cbaa8d578190
- **许可：** 分源许可（CC BY、CC BY-SA、CC BY-NC、CC BY-NC-SA等）；Waymo需登记并使用[独立仓库](https://huggingface.co/datasets/weikaih/WildTrack3D-2M-Waymo)。
- **核对范围：** 2026-12-28 HF API 核对公开非gated、340个文件条目（18 parquet index、314 shards 目录文件等）、固定数据卡和官方docs/VIDEO_DATA.md。未下载大文件或训练。
- **通读：** 已完成
- **对应节点：** [WildTrack3D](../../wiki/entities/paper-wildtrack3d.md)

14来源238,297个训练视图视频、2,289,545轨迹；公开仓4个新增和6个转换来源，CA-1M、SAIL-VOS3D、ADT须按原协议获取并运行转换，Waymo单独访问，部分原RGB视频须从原数据源取。全分辨深度卡片约820GB，勿默认为直接可下载全集。统一格式相机坐标米制中心、W/H/L、旋转、源帧索引及人标/渲染/伪标签来源；伪标签不等同人标。
