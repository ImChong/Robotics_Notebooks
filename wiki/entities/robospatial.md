---
type: entity
tags:
  - benchmark
  - spatial-reasoning
  - robotics
  - nvidia
  - open-source
status: complete
updated: 2026-09-23
arxiv: "2411.16537"
code: https://github.com/NVlabs/RoboSpatial
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./paper-roborefer.md
  - ./refspatial.md
  - ./embspatial.md
  - ./paper-lightnav-0.md
  - ./lightnav-er.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ../overview/spatial-reasoning-benchmarks-technology-map.md
original:
  - ../../sources/papers/robospatial_arxiv_2411_16537.md
sources:
  - ../../sources/papers/robospatial_arxiv_2411_16537.md
  - ../../sources/sites/robospatial-home.md
  - ../../sources/repos/nvlabs-robospatial.md
  - ../../sources/papers/robospatial_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "RoboSpatial（CVPR 2025 Oral，arXiv:2411.16537）：3D scan 自动生成空间 QA；RoboSpatial-Home 被 Qwen3-VL、Gemini Robotics、GR00T N1.5 采用。"
---

# RoboSpatial

**RoboSpatial**（[arXiv:2411.16537](https://arxiv.org/abs/2411.16537)，[项目页](https://chanh.ee/RoboSpatial/)，**CVPR 2025 Oral**）教 **2D/3D VLM** 机器人 **空间理解**：从 3D scan 自动生成 grounding、空间上下文、配置与兼容性 QA；**RoboSpatial-Home** 成为产业 VLM 空间评测核心基准之一。

## 一句话定义

**RoboSpatial 把 3D 场景变成可规模化空间 QA——并给出 RoboSpatial-Home 这条「机器人空间理解」公共标尺。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 2D/3D 视觉-语言模型 |
| POI | Point of Interest | LightNav-ER 评测子项之一 |
| VQA | Visual Question Answering | 视觉问答 |
| ER | Embodied Reasoning | 具身推理；LightNav-ER 八项套件 |

## 为什么重要

- **产业采用：** Qwen3-VL、Gemini Robotics 1.5、NVIDIA GR00T N1.5 均引用 **RoboSpatial-Home**。
- **LightNav-ER 套件：** 博客脚注 [3] 列出 POI + VQA 子项计入 [LightNav-ER](./lightnav-er.md) 八项评测（见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)）。
- **数据引擎可扩展：** NVlabs 发布 **标注生成 pipeline** + HF 数据集 + [RoboSpatial-Eval](https://github.com/chanhee-luke/RoboSpatial-Eval) 脚本。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | Ohio State + NVIDIA |
| **数据集** | HF `chanhee-luke/RoboSpatial-Home` |
| **生成代码** | [NVlabs/RoboSpatial](https://github.com/NVlabs/RoboSpatial) |
| **开源** | **部分开源** pipeline + benchmark + eval；下游模型权重随 GR00T 等 |

## 核心原理与机制

- RoboSpatial（CVPR 2025 Oral，arXiv:2411.16537）：3D scan 自动生成空间 QA；RoboSpatial-Home 被 Qwen3-VL、Gemini Robotics、GR00T N1.5 采用。

## 工程实践

- **部署与复现提示：** 使用本节点方法或资产前，请对照「参考来源」及关联页面核实代码/权重开放状态、评测设定与硬件约束。

## 结论

**RoboSpatial-Home 是 2025 机器人 VLM「空间理解」事实标准之一——POI/VQA 子项也是读 LightNav-ER 分数的入口。**

- 3D→2D 自动 QA 降低人工标注成本
- 四类空间关系（grounding/上下文/配置/兼容性）覆盖 manipulation 前置理解
- 与 [RefSpatial-Bench](./paper-roborefer.md)、[EmbSpatial](./embspatial.md) 分工：Home 偏 scan QA，RefSpatial 偏指代推理
- 开源 pipeline 可扩展到 BOP/GraspNet（官方 roadmap）

## 源码运行时序图

入口：`cd robospatial && python run_generation.py --config configs/example_dataset.yaml`（官方 README 的示例命令；产出为 JSON 标注，再由 `scripts/qa_generator.py <input_dir> --output-mode json --output-path ...` 转成 QA 对）。本仓库是**标注生成流水线**，不含 VLM 训练或评测代码（评测在另一仓库 RoboSpatial-Eval）。

```mermaid
sequenceDiagram
    participant U as 用户 run_generation.py
    participant R as run_generation.py run/process_scene
    participant LD as data_loader (loader_class，如 EmbodiedScanLoader)
    participant G as annotation_generator.py generate_and_save_annotations
    participant SA as spatial_analysis (grounding / relationships)
    participant Q as scripts/qa_generator.py
    U->>R: --config yaml，可选 --scene/--image/--range/--num_workers/--dry-run
    R->>R: load_config，create_loader 用 importlib 按 loader_class 实例化
    R->>LD: list_scenes，读取 generation_progress.json 跳过已完成场景
    R->>R: ProcessPoolExecutor 按场景并行调用 process_scene
    R->>LD: list_images(dataset, scene)
    R->>G: generate_and_save_annotations(loader, dataset, scene, images_ann, config, num_workers)
    loop 每张图像
        G->>LD: list_objects 得到可见物体、唯一类别、floor_bound、全部物体
        G->>SA: calculate_occupied_pixels 用 extrinsic/intrinsic 把 3D OBB 投到图像得到占据图
        G->>SA: get_object_grounding(obj, occupancy_map)
        G->>SA: get_spatial_context 在物体周围的地面空位取点
        loop 物体对 (unique_categories_only 等模式)
            G->>SA: get_spatial_configuration 左右前后等关系
            G->>SA: get_spatial_compatibility 判断能否放入 (can_fit_object_a_in_relation_to_b, can_fit_on_top)
        end
        G->>G: 写 image.annotations.json
    end
    R->>R: 汇总 stats，写 generation_progress.json 与 generation_stats.json
    U->>Q: python scripts/qa_generator.py input_dir --output-mode json
    Q->>Q: 读取 annotations，按关系生成问答对并分层采样，输出 JSON 或上传 Hugging Face
```

图依据：NVlabs/RoboSpatial@7a1b901，读过 README.md、robospatial/run_generation.py、robospatial/annotation_generator.py、robospatial/spatial_analysis/relationships.py（仅 import 与函数签名/调用）、scripts/qa_generator.py（文件头与 argparse，未读 QA 生成细节）；spatial_analysis 各子模块与 data_loader 实现未细读，关系判定的具体几何逻辑不在图中展开。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [RoboRefer / RefSpatial-Bench](./paper-roborefer.md)
- [EmbSpatial-Bench](./embspatial.md)
- [LightNav-ER](./lightnav-er.md)
- [空间推理 benchmark 地图](../overview/spatial-reasoning-benchmarks-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 认知评测层：机器人视角空间推理 QA，可自动打分但离真机执行最远
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：RoboSpatial-Home 成为行业广泛采用的空间理解公共评测基准，用于横向衡量多模态具身模型在真实室内场景中的空间推理精度。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：通过 3D 扫描生成的空间配置与指代问答数据训练和检验模型对物体位置及几何兼容性的视觉空间感知能力。

## 参考来源

- [robospatial_arxiv_2411_16537.md](../../sources/papers/robospatial_arxiv_2411_16537.md)
- [robospatial-home.md](../../sources/sites/robospatial-home.md)
- [nvlabs-robospatial.md](../../sources/repos/nvlabs-robospatial.md)
- [robospatial_lightnav_2026.md](../../sources/papers/robospatial_lightnav_2026.md)
- 源码核对（2026-11-02）：NVlabs/RoboSpatial@7a1b901，读过 README.md、robospatial/run_generation.py、robospatial/annotation_generator.py、robospatial/spatial_analysis/relationships.py、scripts/qa_generator.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [RoboSpatial 主页](https://chanh.ee/RoboSpatial/)
- [RoboSpatial-Home 数据集](https://huggingface.co/datasets/chanhee-luke/RoboSpatial-Home)
