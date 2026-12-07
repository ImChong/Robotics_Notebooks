---

type: entity
tags:
  - paper
  - scene-generation
  - indoor-scene
  - floorplan
  - embodied-ai
  - simulation
  - dataset
  - vlm
  - llm
  - cuhk
status: complete
updated: 2026-12-07
arxiv: "2606.06390"
code: https://github.com/Kairos-HomeWorld/HomeWorld
related:
  - ../concepts/video-as-simulation.md
  - ../concepts/sim2real.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../tasks/vision-language-navigation.md
  - ../entities/physx-omni.md
  - ../entities/paper-physforge-physics-grounded-3d-assets.md
original:
  - ../../sources/papers/homeworld_arxiv_2606_06390.md
  - ../../sources/repos/homeworld.md
sources:
  - ../../sources/papers/homeworld_arxiv_2606_06390.md
  - ../../sources/sites/kairos-homeworld-github-io.md
  - ../../sources/repos/homeworld.md
summary: "HomeWorld（arXiv:2606.06390，ECCV 2026）：文本 prompt → 四阶段可控流水线产出 sim-ready 全屋 furnished 3D（K-D tree LLM 平面图 + 图像分层 roaming + VLM 递归修正 + 可操纵小物）；代码、FloorPlan 模型/数据与 184 家具 GLB 已开源，5K 全屋 3D 数据集待发布。"
---

# HomeWorld（Kairos · Whole-Home Scene Generation）

**HomeWorld**（*Kairos · HomeWorld*，ECCV 2026，arXiv:2606.06390，[项目页](https://kairos-homeworld.github.io/)，[GitHub](https://github.com/Kairos-HomeWorld/HomeWorld)）提出 **从文本到 sim-ready 全屋室内场景** 的统一 **分层组合框架**：在 **3D 住宅数据稀缺** 条件下，先用 **大规模真实平面图 + LLM** 锚定 **全局多房间结构**，再借 **2D 生成先验 + 显式 3D shell** 渐进软装与放置 **可操纵小物体**，并用 **VLM 递归修正** 提升物理与结构可行性。论文策展 **314K 验证矢量住宅平面图**（标题/摘要称 300K，强调 **Chinese Style**）与 **5K 全屋 furnished 3D**（平均 **>15 个可操作物体/场景**）；截至 `@8e5ca62`，代码管线、FloorPlan 模型/数据与 184 个家具 GLB 资产已公开，5K 全屋 3D 数据集待发布。

## 一句话定义

**用 K-D tree 结构化 LLM 生成全屋平面图，再以 3D 空壳约束的分层图像 roaming 软装与 surface-centric 小物放置，经 VLM 迭代修正，输出全局连贯、仿真就绪的多房间家居。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 大语言模型，Stage 1 用于生成 K-D tree 结构化平面图 |
| VLM | Vision-Language Model | 视觉-语言多模态模型，用于开放词表识别与布局修正 |
| CR / OOB | Collision Ratio / Out-of-Boundary Ratio | 物体间穿透碰撞率与超出房间边界比例（越低越好） |
| VD / FOD | Volume Density / Footprint Object Density | 体积密度与足迹物体密度，衡量场景物体丰富度（越高越好） |
| URDF | Unified Robot Description Format | 统一机器人及仿真资产描述格式 |
| GLB / USD | GL Transmission Format Binary / Universal Scene Description | 3D 资产交换与仿真场景格式（仓库提供 `convert_glb_to_usd.py`） |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL / VLA | Reinforcement Learning / Vision-Language-Action | 强化学习与视觉-语言-动作多模态基础策略方向 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |

## 为什么重要

- **从单房间到 whole-home：** 具身学习目标正从 **孤立房间** 转向 **跨房间导航与家务**；需要 **全局拓扑一致** 且 **功能分区合理** 的多房间环境，而非逐 room 拼接。
- **sim-ready 而不只是渲染图：** 输出带 **基础物理属性、纹理与光照**，并强调 **manipulable object 密度**（**>15 个/场景**）——直接服务 **操作/导航 RL** 与 VLA 仿真，而非纯室内设计预览。
- **数据本地化缺口：** **314K 验证中国住宅平面图** 针对 **封闭式厨房、生活阳台** 等 **欧美数据集少见户型**；缓解在 ProcTHOR / Matterport 系环境训练后向中国家庭户型部署时的布局分布偏移（叙事层；闭环迁移仍需单独验证）。
- **与 video WM 互补：** 相对 [Video-as-Simulation](../concepts/video-as-simulation.md) 的 **像素 rollout**，HomeWorld 提供 **可导入仿真引擎的静态 3D 场景资产**；与 [PhysX-Omni](./physx-omni.md) 等 **物体级 sim-ready 生成** 可组成「场景壳 + 资产库」分工。

## 核心原理

| 阶段 | 模块 | 作用 |
|------|------|------|
| **1. Floorplan** | 1.084M 原图提取 → **314K 矢量平面图**（281K/15K/15K） + **K-D tree JSON** | **Qwen3-4B-Instruct LoRA** 条件化生成全屋布局；轴对齐二分树避免 polygon overlap |
| **2. Furnishing** | **Unfurnished 3D shell** + **top-down → ego-centric roaming** | 图像 inpainting（Gemini 3.0 Image Pro Preview）+ **SAM 3 / SAM 3D (Object)**；热力图贪心选视点保跨视角 3D 一致 |
| **3. Refinement** | **VLM refiner 闭环修正** | 输入俯视图 + 结构化 3D layout，迭代输出平移/旋转 corrective action 消除挡门、碰撞、越界 |
| **4. Manipulable objects** | **Surface-centric** 小物合成 + **PhysX-Anything** | 台面/桌面局部图像生成（Qwen-Image）+ VLM 局部坐标恢复 + 物理属性（密度/杨氏模量/泊松比）与轻量过滤 |

### 流程总览

```mermaid
flowchart TB
  subgraph s1 [Stage 1 · Floorplan]
    P[文本 prompt]
    LLM[微调 LLM\nK-D tree JSON + attachments]
    FP[全屋矢量平面图]
  end
  subgraph s2 [Stage 2 · Hierarchical Furnishing]
    SH[Unfurnished 3D shell\nBlender 光照/材质]
    TD[Top-down roaming\n大件家具 inpainting]
    EG[Ego-centric roaming\nSAM-3 / SAM-3D grounding]
  end
  subgraph s3 [Stage 3 · Refinement]
    VLM[VLM refiner\n碰撞/挡门/越界检测]
    LOOP[迭代 corrective action]
  end
  subgraph s4 [Stage 4 · Manipulable]
    SURF[Surface-centric 小物放置]
    SIM[物理属性 + 纹理 + 光照\nsim-ready 全屋 3D]
  end
  P --> LLM --> FP
  FP --> SH --> TD --> EG
  EG --> VLM --> LOOP
  LOOP -->|通过或达上限| SURF --> SIM
  LOOP -->|未通过| EG
```

### 方法栈要点

1. **K-D tree 作为 LLM 输出空间：** 交替垂直/水平切分室内区域，叶节点赋 room type，门窗等附件单独序列化为 JSON；比直接回归多边形 **更易约束、可确定性反解** 为拓扑图，显著降低多边形重叠与轮廓空洞。
2. **3D shell 锚定 2D lifting：** 在 Blender 实例化带基础光照与材质的空壳，缓解 Text2Room 类 **无约束 roaming 的几何漂移**；对 **非矩形房间** 尤其重要。
3. **分层 roaming 与热力图选视点：** 全局 top-down 标注门/窗/邻室关系后做大件布局；ego 阶段将地面离散为网格，按覆盖热力图贪心挑选视点以补 **遮挡细部与墙挂物**。
4. **VLM 闭环修正数据构造（论文 §3.3）：** 训练集由 **受控 corruption**（碰撞、挡门、越界、浮空、尺度/类别异常）+ **oracle repair action**（最小分离方向位移/旋转）+ **model-in-the-loop** 滚出样本三部分组成，将修正建模为序列决策。
5. **物理属性与局部对齐（论文 §3.4–§3.5）：** 台面小物先在支撑家具局部坐标系预测再映射至全局房间坐标（保证家具旋转平移后对齐）；使用 **PhysX-Anything** 推断材质属性并由密度×网格体积估算质量；壳体纹理优先复用 3D-FRONT，否则 2D 生成；主顶灯按中心放置、辅灯走规则模板。

## 源码运行时序图

入口：平面图推理 `bash floorplan/inference_qwen3.sh <ckpt> demo_data homeworld_predictions.jsonl`（在 LLaMA-Factory 根目录调 `scripts/vllm_infer.py`）；数据准备依次执行 `dataset_floorplan_utils/` 下的 `filter_data.py`、`0_extract_data_v2.py`、`classify.py`；顶视软装 `bash scripts/create_top_view_generation.sh`；中心视重建 `python furniture/center_view_generation_openai/main.py --room_path ... --furniture_path ... --output_dir ...`；布局修正 `bash furniture/revise_layout/run_revise.sh`；台面小物先运行 `python object/extract_surface_info.py --layout_json ... --glb_dir ... --output_path ...`，再接 `object/generate_image/`、`object/parse/` 与 `object/merge/`。

```mermaid
sequenceDiagram
  autonumber
  participant FP as floorplan/inference_qwen3.sh
  participant DP as dataset_floorplan_utils
  participant TV as create_top_view_generation.sh
  participant CV as center_view/main.py
  participant RL as revise_layout/run_revise_layout.py
  participant OB as object/extract_surface_info.py
  participant IO as Blender 4.5 与资产输出

  FP->>DP: 调 LLaMA-Factory vllm_infer.py 输出 jsonl 并经 kdtree2topology 转拓扑
  DP->>IO: filter_data 与 0_extract_data_v2 及 classify 按房型输出房间 JSON
  TV->>IO: 0_top_view_render.py 调 Blender 渲染空房顶视图 0_render_raw.png
  TV->>TV: 1_inpainting 修图，4_top_view_recognize 识别家具并由 5_sam3 分割掩码
  TV->>TV: 6_top_view_alignment 对齐，7_top_view_bbox 系列用 VLM 修正包围盒与朝向
  TV->>IO: 8_organize_json_file 匹配 GLB 资产，9_object_placement 渲染终图
  loop 每个覆盖优化相机视角
    CV->>IO: camera_poses 规划机位并调 load_blender_scene_render.py 渲染视角图
    CV->>CV: run_nano_banana 修复，run_sam 与 run_sam_3d 重建并 run_glb_alignment 对齐
  end
  CV->>CV: analyze_layout 与 furniture_json_revision 执行两轮检查与修正
  RL->>RL: geometric_issues 预检与 draw_layout 绘图并调 vertex_client call_llm
  RL->>IO: 房型 fixtures 补件后写入 4_furniture_layout_revise.json 与报告
  OB->>IO: 解析家具 GLB 向上支撑平面输出 table_info.json
  OB->>IO: generate_image 合成台面图，parse 识别小物并经 merge 合并 JSON
```

图依据：`Kairos-HomeWorld/HomeWorld@8e5ca62`（2026-12-07 核对），通读了 `README.md`、`floorplan/inference_qwen3.sh`、`floorplan/kdtree2topology/kdtree2topology.py`、`dataset_floorplan_utils/0_extract_data_v2.py`、`scripts/create_top_view_generation.sh`、`furniture/center_view_generation_openai/main.py`、`furniture/revise_layout/run_revise_layout.py` 与 `object/extract_surface_info.py`（及 `object/generate_image/generate_countertop.py`、`object/parse/parse_countertop.py`、`object/merge/merge_countertop.py`）；未下载 Hugging Face 权重与 GLB 资产、未配置 API 密钥或实际运行 Blender 与模型推理。

## 工程实践

- **环境拆分与硬件约束（`README.md` 实核）：**
  - 基础脚本与 API 调用需 Python 3.12（`numpy`、`scipy`、`shapely`、`trimesh`、`opencv-python`、`openai`、`google-auth` 等），无全局锁文件，按需分阶段安装。
  - **Blender 4.5**（`BLENDER_EEVEE_NEXT`）用于空壳与布局渲染及资产转换；`bpy` 脚本须由系统 Blender 自带 Python 触发，`utils/convert_glb_to_usd.py` 可将 `furniture/top_view_3d_assets/` 批量导出为 `.usdc`。
  - **依赖冲突隔离：** Floorplan 推理需独立检出 **LLaMA-Factory + vLLM**（`qwen3_nothink` 模板、`max_new_tokens=4096`、`temperature=0.7`、`top_p=0.9`、`cutoff_len=8192`）；**SAM 3** 需 Python 3.12+ / PyTorch 2.7+ / CUDA 12.6+；**SAM 3D Objects** 需 Linux x86-64 / Python 3.11 / PyTorch 2.5.1 / CUDA 12.1 / **≥ 32 GB VRAM**——因二者在 Python、CUDA、`timm` 与 `ftfy` 版本上冲突，官方建议分环境运行（仅 `center_view_generation_openai` 同时导入两者时需手动拆分或解决依赖）。
  - **Qwen-Image** 用于台面/桌面图像合成（BF16 权重、`device_map="balanced"`）。
- **外部 API 与开源资产依赖：**
  - 图像修复/编辑与物体识别走 OpenAI 兼容接口（`OPENAI_API_KEY` / `OPENAI_API_URL`），官方默认采用 `gemini-3-pro-image-preview` 修图、`gpt-5-pro` 或 `gemini-3.1-pro-preview` 识别；`furniture/revise_layout/` 另走 Google Cloud Vertex AI ADC（默认 `google/gemini-3.1-pro-preview`）。
  - 公开 Hugging Face 资产包括 `Wenbo-huggingface/HomeWorld-FloorPlan-Gen`、`Wenbo-huggingface/HomeWorld-Floorplan` 与 `Wenbo-huggingface/HouseHold-Assets`（184 个 `.glb` 家具资产，`CC-BY-NC-SA-4.0`）。
- **论文方法与开源生产代码差异：**
  - **布局修正（`furniture/revise_layout/`）：** 开源生产管线未采用论文 §3.3 的微调 VLM，而是使用 **几何预检（`door_depth=0.8m` 门前净空、碰撞、出界、单位自识别 mm/m）+ 前沿 VLM 推理（默认 `image_json` 俯视图模式）+ 分房型确定性补件（`kitchen`/`livingroom`/`bedroom`/`storage_room`/`study_room`/`wardrobe`）**；README 说明其跨房间泛化与质量高于早期微调 refiner。
  - **空房规则兜底（`furniture/room_furnish/`）：** 针对 `storage_room`、`study_room`、`wardrobe` 三类缺少初始家具的房间，支持直接按面积分档与门前净空规则做确定性布局（不调用 Gemini）。
  - **支撑面解析（`object/extract_surface_info.py`）：** 在 GLB 网格的 Blender Z-up 坐标下选取最高有效朝上水平面（1 cm 高度带内、面积 ≥ 最大候选面 20%，滤除镜框/薄顶盖与床/椅等非支撑类目）；无可用几何时直接跳过报错，严禁退化为整物体包围盒高度。
- **开源状态与仿真就绪度：**
  - 代码（ECCV 2026 `@8e5ca62`）、FloorPlan 模型/数据集及 184 个家具 GLB 已开源；论文宣称策展的 **5K 全屋 furnished 3D 场景** 在仓库 README 中尚未放出下载链接。
  - 输出资产附着纹理、启发式光照与基于 PhysX-Anything 的材质/质量估算，可通过 GLB/USD 导入下游仿真器；但**不含**开箱即用的复杂关节 URDF 定义或物理引擎实测闭环参数，接入 MuJoCo / Isaac 等引擎仍需按任务补充碰撞网格与关节校验（见 [Manipulation](../tasks/manipulation.md)）。

## 数据集（发布进展）

| 资源 | 规模 | 状态与特点 |
|------|------|------------|
| **Real-World Floorplan** | **300K**（论文 curation **314K** validated，来自 1.084M 原图） | **已开源**（HF `HomeWorld-Floorplan`）；**Chinese Style**、rich caption、**fully vectorized**（墙/门/窗/房间拓扑，281K/15K/15K 划分） |
| **HouseHold-Assets（家具库）** | **184** 个 `.glb` 资产 | **已开源**（HF `HouseHold-Assets`，`CC-BY-NC-SA-4.0`）；与仓库内墙地纹理与门窗模型配套 |
| **Furnished Whole-Home 3D** | **5K** | **待发布**（仓库 README 暂未附链接）；复杂几何、**manipulable objects**、**>15** 可操作物体/场景（论文 Table 1） |

## 实验与评测

- **平面图生成定量（arXiv §4.1 Table 2 & §4.3 消融）：** 基于 Qwen3-4B-Instruct LoRA 微调，随机采样 500 个平面图对比 ProcTHOR-10K：
  - **Graph Validity**（全连通拓扑比例）：**87.7%** vs **72.6%**（+15.1%）；
  - **Graph Diversity**：Typed **22.4** vs **6.2**，Untyped **6.9** vs **2.3**；
  - **K-D tree 表示消融（500 样本）：** 改用常规多边形表示（w/o K-D tree）时，**9.2%** 出现房间多边形重叠、**2.0%** 出现轮廓空洞，房间不连通率从 **12.3%** 升至 **16.2%**。
- **平面图用户研究（Table 3，24 名参与者，3 分制排序）：** Reasonability **2.20**、Richness **2.34**、综合均值 **2.27**，高于 Floorplan-Diffusion（2.13 / 1.81 / 1.97）与 FloorPlan-LLaMA（1.85 / 2.00 / 1.93）。
- **家具布局定量（arXiv §4.2 Table 4，4 类房间各 25 样本）：** 对比 LayoutGPT、Holodeck、LayoutVLM：
  - **CR↓**（碰撞率）：**0.05**（LayoutGPT 0.05 / Holodeck 0.07 / LayoutVLM 0.20）；
  - **OOB↓**（出界率）：**0.01**（0.01 / 0.02 / 0.01）；
  - **VD↑**（体积密度）：**0.35**（0.22 / 0.22 / 0.27）；
  - **FOD↑**（足迹物体密度）：**4.16**（1.99 / 2.10 / 2.15）。
- **家具布局用户研究（Table 5，30 人，10 组全屋+单房样本）：** Reasonability **0.807**、Aesthetics **0.827**、Complexity **0.797**、平均 **0.811**，显著高于 Holodeck（0.420）、LayoutVLM（0.265）与 LayoutGPT（0.180）。
- **四模块消融（arXiv §4.3 Table 6）：**
  - 去 Top-down Roaming：CR 0.05→0.09、OOB 0.01→0.02、VD 0.35→**0.22**、FOD 4.16→2.6；
  - 去 Ego-centric Roaming：CR 0.05→0.07、OOB 0.01→0.02、VD 0.35→**0.20**、FOD 4.16→3.44；
  - 去 VLM Refiner：CR 0.05→**0.20**、OOB 0.01→**0.05**、VD 0.33、FOD 3.02；
  - 去 Manipulable Object Placement：CR/OOB 不变（0.05/0.01）、VD 0.33、FOD 骤降至 **1.82**。

## 结论

**在 3D 住宅数据稀缺下，用「K-D tree LLM 平面图 + 2D 生成先验 + 显式 3D shell + VLM 迭代修正」四阶段分层组合，把文本一次性转化为全局连贯、高交互密度的 furnished 全屋 3D。**

1. **K-D tree 决定平面图结构下限** — 轴对齐切分直接消除了多边形重叠（w/o K-D tree 为 9.2%）与轮廓空洞（2.0%），连通率达到 87.7%（+15.1% over ProcTHOR-10K）。
2. **显式 3D shell + 双层 roaming 分工明确** — Top-down 锚定全局功能布局（去掉后 VD 0.35→0.22），Ego-centric 补全遮挡与墙挂细部（去掉后 VD 0.35→0.20）。
3. **VLM 闭环修正是物理可行性的关键闸门** — 去掉 Refiner 后碰撞率 CR 从 0.05 飙升 4 倍至 0.20、出界率 OOB 从 0.01 升至 0.05；而开源生产管线已将微调 VLM 迭代升级为「几何预检 + 前沿 VLM + 确定性补件」。
4. **Surface-centric 放置拉升可操作密度** — 贡献了超过一半的足迹物体密度（FOD 1.82→4.16），使全屋平均 **>15** 个可操作物体/场景。
5. **本地化数据价值真实但完整 3D 集尚待放出** — 314K 中文住宅矢量平面图与 Qwen3-4B 模型及 184 个 GLB 资产已公开，但 5K 全屋 3D 场景数据集仍待后续链接释放。
6. **边界清醒** — 流水线重度依赖外部闭源图像/多模态大模型 API（Gemini 3 Pro Image / Gemini 3.1 Pro / GPT-5 Pro）且具身交互仍为定性展示，闭环 RL/VLA 成功率与动力学仿真基准尚未在论文主表量化。

## 与其他工作对比（论文 Table 1 编译）

| 方向 | 代表 | 与 HomeWorld 的差异 |
|------|------|---------------------|
| 仅 2D 平面图 | RPLAN、MSD、ResPlan | 无 furnished 3D / sim-ready |
| 设计/合成家居 | 3D-FRONT、Structured3D | 规模或 **manipulable** 不足 |
| 程序化 synthetic | ProcTHOR-10K、Infinigen | 规则/资产库（1633 交互实例）受限，拓扑多样性低于 HomeWorld |
| LLM/VLM 布局 | Holodeck、LayoutVLM、LayoutGPT | 多 **room-level** 或缺乏统一高密度可操纵小物生成 |
| 2D lifting roaming | Text2Room、HouseCrafter | **缺强 3D shell 约束**，难 scale 到 whole-home |
| 物体级 sim-ready 生成 | [PhysX-Omni](./physx-omni.md)、[PhysForge](./paper-physforge-physics-grounded-3d-assets.md) | **单资产/部件**；HomeWorld 做 **全屋实例化** |

## 常见误区与局限

- **误区：** 把 **「sim-ready」** 等同于 **任意引擎零配置导入**；论文生成的资产虽含基础物理属性与材质且仓库提供 GLB→USD 脚本，仍需核对碰撞网格、摩擦系数、铰接关节定义与目标仿真器（MuJoCo、Isaac、SAPIEN 等）的对接细节（见 [Manipulation](../tasks/manipulation.md)）。
- **误区：** 与 **Kairos 3.0**（[kairos-agi 原生视频/WAM 世界模型栈](./paper-kairos-native-world-model-stack.md)）混淆——**品牌名相近、任务不同**；HomeWorld 是 **静态室内 3D 场景合成**，不是流式视频世界模型。
- **工程局限：** 完整生成管线重度依赖外部商业 API（Gemini 3 Pro Image Preview、GPT-5 Pro、Vertex Gemini 3.1 Pro Preview），且本地 SAM 3 与 SAM 3D Objects（需 ≥32 GB VRAM）存在环境冲突；5K 全屋 3D 场景集截至 `@8e5ca62` 尚未随仓发布下载链接。
- **评测局限：** 论文主实验聚焦平面图拓扑、布局碰撞/出界/密度与人类审美偏好，闭环 **RL/VLA 任务增益** 在项目 demo 中仅为 **定性展示**，动态可变形物体、液体与铰接柜门开关成功率未纳入主定量表。

## 关联页面

- [Video-as-Simulation](../concepts/video-as-simulation.md) — 像素级交互仿真 vs 静态 3D 场景资产
- [Generative World Models](../methods/generative-world-models.md) — 2D 先验 + 3D 约束的组合生成范式
- [Sim2Real](../concepts/sim2real.md) — 仿真场景规模化与分布匹配
- [Manipulation](../tasks/manipulation.md) — 可操作物体与操作仿真数据链
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md) — 室内语言导航 benchmark 与户型数据
- [PhysX-Omni](./physx-omni.md) — 物体级 sim-ready 3D 生成对照
- [Kairos（原生世界模型栈）](./paper-kairos-native-world-model-stack.md) — **同名不同项目**：kairos-agi 视频/WAM 栈

## 参考来源

- [HomeWorld 论文归档（arXiv:2606.06390）](../../sources/papers/homeworld_arxiv_2606_06390.md)
- [Kairos · HomeWorld 项目页](../../sources/sites/kairos-homeworld-github-io.md)
- [Kairos-HomeWorld/HomeWorld 代码索引](../../sources/repos/homeworld.md)

## 推荐继续阅读

- [arXiv 摘要与 PDF](https://arxiv.org/abs/2606.06390)
- [项目页 Method 与 Generation Results](https://kairos-homeworld.github.io/) — 四阶段图与全屋/功能房间样例
- [具身交互 demo 视频](https://kairos-homeworld.github.io/assets/videos/homeworld_interaction_video.mp4) — 生成场景中的交互定性
