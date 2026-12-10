# hovsg/HOV-SG：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/hovsg/HOV-SG
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`setup.py`、`application/create_graph.py`、`application/visualize_query_graph.py`、`application/eval/evaluate_graph.py`、`application/eval/evaluate_sem_seg.py`、`config/eval_graph.yaml`、`config/eval_sem_seg.yaml`、`hovsg/graph/graph.py`、`hovsg/utils/clip_utils.py`、`hovsg/utils/eval_utils.py`（提交 `d6e65a53c8be6faec3f01f00d1644d967f89e605`）。
- **通读：** 已完成
- **核对的提交：** `d6e65a53c8be6faec3f01f00d1644d967f89e605`
- **README：** https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/README.md
- **维护方短描述：** [RSS2024] Official implementation of "Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation"
- **文档段落：** 环境搭建、OpenCLIP/SAM 权重、HM3DSem/ScanNet/Replica 数据准备、场景图构建与自然语言查询、语义分割评测、许可说明
- **核对结论：** 该仓库是 RSS 2024 论文《Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation》的官方实现，核心类 `hovsg.graph.graph.Graph` 将位姿对齐的 RGB-D 序列经 Segment Anything Model（SAM）类无关分割与 OpenCLIP（如 `ViT-H-14` 或 OVSeg 微调权重）逐掩码融合为三维点云特征图，再分层构建“楼层—房间—物体”开放词汇 3D 场景图与跨楼层 Voronoi 导航图。仓库基于 Hydra 配置驱动（`config/*.yaml`），提供构建（`application/create_graph.py`）、交互式自然语言查询可视化（`application/visualize_query_graph.py`，依赖 OpenAI API 解析层级查询）、以及针对 HM3DSem/ScanNet/Replica 的场景图与语义分割评测入口（`application/eval/`）。`LICENSE` 文件为 MIT 许可证，但 README 许可证段落注明“学术使用以 MIT 发布，商业用途请联系作者”。
- [README.md](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/README.md)
- [application/create_graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/application/create_graph.py)
- [application/visualize_query_graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/application/visualize_query_graph.py)
- [hovsg/graph/graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/hovsg/graph/graph.py)
