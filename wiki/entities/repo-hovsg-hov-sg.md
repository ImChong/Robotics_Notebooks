---
type: entity
status: complete
project_id: repo-hovsg-hov-sg
updated: '2026-12-10'
tags:
- repo
- github
summary: hovsg/HOV-SG 的独立仓库级详情；RSS 2024 层次化开放词汇 3D 场景图（楼层/房间/物体 + 跨楼层导航图）官方实现。
code: https://github.com/hovsg/HOV-SG
repository_owner: hovsg
original:
- ../../sources/repos/repo-hovsg-hov-sg.md
sources:
- ../../sources/repos/repo-hovsg-hov-sg.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# HOV-SG 仓库详情 | hovsg/HOV-SG

## 一句话定义

`hovsg/HOV-SG` 是 RSS 2024 论文《Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation》的官方实现，利用 SAM 与 OpenCLIP 从带位姿 RGB-D 序列构建“楼层—房间—物体”三层开放词汇 3D 场景图及跨楼层导航图。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| HOV-SG | Hierarchical Open-Vocabulary 3D Scene Graphs | 本仓库实现的层次化开放词汇三维场景图框架 |
| SAM | Segment Anything Model | Meta 的通用图像分割基础模型，用于提取类无关物体掩码 |
| CLIP | Contrastive Language-Image Pre-training | 视觉-语言对齐编码器（本仓使用 `open_clip`），用于开放词汇检索 |
| HM3DSem | Habitat-Matterport 3D Semantics | 多楼层室内语义数据集，用于构建与评测多楼层场景图 |

## 为什么重要

稠密点云或体素级开放词汇特征图在大型多楼层建筑中存储开销巨大，且难以直接响应包含空间层级约束的导航指令（例如“第 0 层客厅里的椅子”）。`HOV-SG` 通过合并 3D 实例掩码并抽象出 Floor/Room/Object 三层语义节点与基于 Voronoi 的可行走导航图（`hovsg/graph/navigation_graph.py`），在保持开放词汇查询能力的同时显著压缩地图表示体积，并支持跨楼层长程自然语言导航任务。

## 核心机制与资料入口

代码以 `hovsg` 包为核心，配合 `application/` 下的 Hydra 脚本与 `config/` 配置运行：

- **特征图提取（`hovsg/graph/graph.py`、`hovsg/models/sam_clip_feats_extractor.py`）**：`Graph.create_feature_map()` 读取 `HM3DSemDataset`/`ScannetDataset`/`ReplicaDataset` 的带位姿 RGB-D 帧，累积体素降采样的 `full_pcd`，并用 `SamAutomaticMaskGenerator` 生成每帧掩码、结合 `open_clip`（`ViT-H-14` 或 `ViT-L-14`）提取多模板文本对齐的像素与掩码级 CLIP 特征，最后保存 `full_pcd.ply`、`masked_pcd.ply` 与 `mask_feats.pt`。
- **层次化场景图构建（`application/create_graph.py`、`hovsg/graph/`）**：当数据集为 `hm3dsem` 且 `create_graph` 开启时，`hovsg.build_graph()` 对点云按高度峰值分割楼层（`Floor`）、基于距离变换与 Voronoi 图划分房间（`Room`）并赋予视图嵌入房间标签，通过 `DBSCAN` 与重叠融合聚合三维物体实例（`Object`），导出为结构化 JSON/PLY 与 `NetworkX` 图及 `nav_graph`。
- **自然语言查询与评测（`application/visualize_query_graph.py`、`application/eval/`）**：查询阶段调用 `hovsg/utils/llm_utils.py`（依赖 OpenAI API 与环境变量 `OPENAI_KEY`）将自然语言拆解为楼层/房间/物体提示，调用 `Graph.query_hierarchy()` 检索 Top-K 物体并用 Open3D 高亮；`evaluate_graph.py` 与 `evaluate_sem_seg.py` 分别评测 HM3DSem 层次图指标及 ScanNet/Replica 语义分割 mIoU/mAcc。

### 项目流程

```mermaid
flowchart LR
    RGBD["带位姿 RGB-D 序列<br/>HM3DSem / ScanNet / Replica"] --> Feat["Graph.create_feature_map()<br/>SAM 掩码 + OpenCLIP 特征融合"]
    Feat --> Save["保存 full_pcd.ply / masked_pcd.ply / mask_feats.pt"]
    Save --> Build["Graph.build_graph() (HM3DSem)<br/>Floor -> Room -> Object + Voronoi 导航图"]
    Build --> Query["visualize_query_graph.py<br/>LLM 解析层级指令 + CLIP 相似度检索"]
    Save --> EvalSeg["evaluate_sem_seg.py<br/>ScanNet / Replica 语义分割评测"]
    Build --> EvalGraph["evaluate_graph.py<br/>HM3DSem 场景图评测"]
```

## 源码运行时序图

以下基于 `application/create_graph.py` 与 `application/visualize_query_graph.py` 展示场景图构建与语言查询的关键调用时序：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "application/create_graph.py"
    participant G as "Graph (hovsg/graph/graph.py)"
    participant Models as "OpenCLIP & SAM"
    participant QCLI as "application/visualize_query_graph.py"
    participant LLM as "hovsg/utils/llm_utils.py"

    CLI->>G: "Graph(params) 初始化 CLIP, SAM 与 Dataset"
    G->>Models: "加载 ViT-H-14 与 sam_vit_h 检查点"
    CLI->>G: "hovsg.create_feature_map()"
    G->>Models: "逐帧提取掩码与掩码级 CLIP 特征并融合 3D 点云"
    CLI->>G: "save_masked_pcds / save_full_pcd / save_full_pcd_feats"
    CLI->>G: "hovsg.build_graph(save_path) 生成 floors/rooms/objects/nav_graph"
    QCLI->>G: "hovsg.load_graph(...) & generate_room_names(...)"
    QCLI->>G: "hovsg.query_hierarchy(query, top_k=5)"
    G->>LLM: "解析 floor / room / object 层级约束"
    G-->>QCLI: "返回匹配 Floor, Room 列表与 Object 点云供 Open3D 展示"
```

图依据：`application/create_graph.py`、`application/visualize_query_graph.py` 与 `hovsg/graph/graph.py`。

## 工程实践

- **环境安装顺序**：README 强调先 `conda env create -f environment.yaml`，激活后再单独执行 `conda install habitat-sim -c conda-forge -c aihabitat`，最后 `pip install -e .` 安装 `hovsg`；否则易出现 `habitat-sim` 依赖冲突。
- **内存与数据集路径配置**：生成 `hm3dsem_walks` 全帧真值（`create_hm3dsem_walks_gt.py`）时官方建议至少 `128 GB RAM`；此外 `config/eval_graph.yaml` 与 `config/eval_sem_seg.yaml` 中包含 `/home/SOME_USERNAME/...` 占位路径，运行前须按本地目录覆盖 Hydra 参数。
- **外部模型与 API 依赖**：构建特征图需提前下载 OpenCLIP（`laion2b_s32b_b79k.bin` 或 OVSeg 权重）与 SAM（`sam_vit_h_4b8939.pth`）至 `checkpoints/`；交互查询脚本需配置 `export OPENAI_KEY=...`。另外 `create_graph.py` 明确跳过 Replica 与 ScanNet 的层次图构建，这两个数据集仅用于语义分割评测。

## 局限

- 本页基于提交 `d6e65a5` 的静态源码与文档核对，未配置 Habitat-Sim、下载大模型权重或运行场景图构建与评测脚本。
- **许可范围提示**：仓库 `LICENSE` 文件为 MIT 许可证，但 README `License` 小节补充声明“学术使用以 MIT 协议发布，商业用途请联系作者”；商业应用前建议向作者进一步确认授权。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/hovsg/HOV-SG)
- [核对的 README](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/README.md)
- [application/create_graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/application/create_graph.py)
- [application/visualize_query_graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/application/visualize_query_graph.py)
- [hovsg/graph/graph.py](https://github.com/hovsg/HOV-SG/blob/d6e65a53c8be6faec3f01f00d1644d967f89e605/hovsg/graph/graph.py)
- [档案与版本信息](../../sources/repos/repo-hovsg-hov-sg.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
