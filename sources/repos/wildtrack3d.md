# WildTrack3D 官方源码

- **类型：** repo
- **原文：** https://github.com/weikaih04/wildtrack3d
- **固定版本：** [84d1f01d8b63d0358dbbc2f680079416decc05b6](https://github.com/weikaih04/wildtrack3d/tree/84d1f01d8b63d0358dbbc2f680079416decc05b6)
- **许可：** SAM License（根目录 LICENSE 2025-11-19），使用与再分发有约束，不是MIT/Apache。
- **核对范围：** README、LICENSE、docs/INFERENCE.md、MODEL.md、VIDEO_DATA.md、wilddet3d/tracker.py、unified/s2.py、memory3d.py、wt3d/boxes.py；实际固定版本纯CPU 5项数值断言、174核心Python文件AST解析。未下载权重或运行Torch/CUDA。
- **通读：** 已完成
- **对应节点：** [WildTrack3D](../../wiki/entities/paper-wildtrack3d.md)

旧 [WildDet3D](https://github.com/allenai/WildDet3D) 的图像模型继续在此 repo维护，原权重仍可加载，不是同论文。当前发布版视频8轮和16帧长上下文1轮；论文4轮。README更新评测RGB 30.7、RGB-D43.5 3D AUC，HF card仍展示论文27.5/41.6。

实际 track API 单目，RGB-D评测脚本或detect另行支持；默认2FPS采样。tracker.py用FrameGeometry调内参与框至完整输入，再逐帧UnifiedStream.encode/step并转回原分辨率。Memory3D按对象读取最近8次有效写入，state默认最多64帧项。wt3d/boxes.py验证内部W,L,H与外部W,H,L的转换。5个断言：非等尺寸角点跨度、Vis4D维度排序、往返转换、投影坐标、掩码半开框；AST 174个文件成功。无整包GPU推理。
