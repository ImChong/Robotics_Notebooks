# bboVisO：鸟类自由飞行重建论文的软件存档

- **固定版本：** [Zenodo 22106816 v1.8.0](https://zenodo.org/records/22106816)；[维护中 GitHub 仓库](https://github.com/bbo-lab/bboVisO)不是论文固定快照。
- **核对范围：** 下载三份 ZIP 并逐份比对 Zenodo MD5；核对 bboVisO README、pyproject、CLI 和位姿文本写出路径，以及数据提取、分析软件包目录。未运行完整管线。
- **通读：** 已完成
- **包内分工：** bboVisO 接收标定、相机时间偏移、逐相机地标标注与地图坐标，输出帧号、位置、四元数和重投影误差；tetherless-extractor 负责配置解析及坐标系变换；junker-bird 提供结果分析和出图。
- **许可证口径：** Zenodo 元数据与其 bboVisO 的 pyproject 标注 LGPL-3.0-or-later，论文 Code availability 写 LGPL 2.1。复用前按拟采用版本及其许可证文件核对，不将其中一种推定适用于全部包。论文正文另为 CC BY 4.0。
