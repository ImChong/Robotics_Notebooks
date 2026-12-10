# realsenseai/meta-intel-realsense：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/realsenseai/meta-intel-realsense
- **入库日期：** 2026-12-10
- **核对范围：** readme.md 与 conf/layer.conf、根 LICENSE 的材料范围及第三方条款。
- **通读：** 已完成
- **核对的提交：** `67d11b1aacb456ccf7cdfa1127b8fa6594cf7ab4`
- **README：** https://github.com/realsenseai/meta-intel-realsense/blob/67d11b1aacb456ccf7cdfa1127b8fa6594cf7ab4/readme.md
- **维护方短描述：** Yocto layer for realsense-sdk and librealsense
- **构建与边界：** 这是 Yocto 构建层，不是 RealSense 驱动或 ROS 节点本体。固定提交的层配置声明兼容 scarthgap，并依赖 openembedded-layer；镜像可选工具、示例和 Python 包。README 提醒其所述分支的 Python 包存在兼容问题，不把该提醒推广到全部分支。层的根许可与 librealsense 等第三方组件的许可要分别核对。未执行镜像构建或接相机。
- [源码入口](https://github.com/realsenseai/meta-intel-realsense/blob/67d11b1aacb456ccf7cdfa1127b8fa6594cf7ab4/conf/layer.conf)
- [边界证据](https://github.com/realsenseai/meta-intel-realsense/blob/67d11b1aacb456ccf7cdfa1127b8fa6594cf7ab4/LICENSE)
