---
type: entity
project_id: archeone-3d
arxiv: "2612.19038"
project: https://archeone-ai.github.io/ArcheOne-3D/
code: https://github.com/ArcheOne-AI/ArcheOne-3D
tags: [paper, computer-vision, object-detection, spatial-grounding, multimodal]
status: complete
updated: 2026-12-20
summary: "ArcheOne-3D 将 RGB、相机内参、可选深度和指令或二维提示统一为语言模型输入，直接生成相机坐标系下的米制三维框和类别。"
original: ../../sources/papers/archeone-3d-arxiv-2612-19038.md
sources:
  - ../../sources/papers/archeone-3d-arxiv-2612-19038.md
related:
  - ../methods/object-detection.md
  - ../methods/robot-visual-perception.md
  - robotwin.md
---

# ArcheOne-3D：开放场景中的指令驱动三维目标定位 / Grounding Any 3D Object in the Wild

## 一句话定义

给一张图、相机内参和一条指令或二维提示，ArcheOne-3D 直接输出指代物体的米制三维框和类别；可选的配准深度帮助定位，但它既不重建物体网格，也不直接输出机器人动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| MLLM | Multimodal Large Language Model | 自回归生成结构化三维框的多模态模型 |
| RGB-D | Red, Green, Blue and Depth | 对齐的彩色图与深度图 |
| IoU | Intersection over Union | 三维预测框与真值框交并比 |
| AP | Average Precision | 本文分别按框重叠与归一化中心距离计算 |
| VLA | Vision-Language-Action | 下游操作策略，不等于本文定位模型 |

## 为什么重要

如果用户说「找离床头柜最近的枕头」，只识别出枕头或在图上画 2D 框还不够。ArcheOne-3D 学习把指令直接对应到带尺寸与朝向的 3D 框，不要求先生成 2D 框再升维。机器人要用这些框规划，还需把相机坐标变换到机器人坐标，并分别验证几何精度与执行结果。

## 核心原理与方法

1. **数据**：由 Omni3D 和 WildDet3D 资料筛除几何无效或可见性差的物体，结合模型生成描述、用标注构造空间关系，再检查指令与目标一致性、歧义和重复。论文报告 85.8 万图像及对应深度、469 万三维框、1.35 万类、850 万指令—回答对。七类提示是类别、二维框、二维点、含类别描述、不含类别描述、常识推理、空间推理。
2. **输入**：Qwen3.5-4B 的视觉编码器处理 RGB；可选配准 RGB-D 经冻结的 LingBot-Depth 编码并对齐成独立空间 token，不叠到 RGB token 上。相机内参与指令用文字编码；二维框或点则用 SAM 2.1 提示编码器和独立对齐层，避免把像素坐标直接分词。
3. **训练**：七类任务共享自回归语言建模目标，无专用框预测头或额外几何损失。一半训练样本省掉空间 token、绕过深度分支；不是输入全零深度图。论文使用全量指令数据训练 2 个 epoch，更新 LLM 和新增对齐层，视觉与深度编码器冻结。
4. **输出约定**：JSON 数组每项为 `bbox_3d` 与 `label`。框索引 0–2 是中心 XYZ（米），3–5 是物体轴尺寸 XYZ（米），6–8 是 roll/pitch/yaw 除以 π。相机轴向为右、下、前，原点在相机；旋转按 `Rz(yaw) · Ry(pitch) · Rx(roll)` 恢复，旋转前先把归一化角乘 π。类别提示可返回多个实例。

```mermaid
flowchart LR
    RGB["单张 RGB"] --> V["Qwen 视觉 token"]
    D["可选配准 RGB-D"] --> G["LingBot-Depth 空间 token"]
    T["指令和相机内参"] --> L["文本 token"]
    P["可选 2D 点或框"] --> S["SAM 2.1 提示 token"]
    V --> M["共享自回归模型"]
    G --> M
    L --> M
    S --> M
    M --> O["相机坐标下的 9D 框与标签"]
```

## 实验评测与对比

| 作者评测 | RGB 或对照 | ArcheOne-3D 加配准深度 / 迁移 | 口径 |
| --- | --- | --- | --- |
| 域内七任务均值（表 3） | AP_D 27.3%，AP_I 11.2% | AP_D 66.4%，AP_I 34.9% | AP_D 比较按物体大小归一化的中心距离；AP_I 基于三维框 IoU |
| ScanNet、Stereo4D（表 4） | AP_D 36.4%、6.0% | AP_D 59.9%、47.7% | Stereo4D 用立体视差深度；单 RGB 的 ScanNet AP_D 低于 WildDet3D 的 56.5% |
| SUNRefer（表 4） | Acc@0.5 28.8%，Acc@0.25 53.7% | 37.4%、62.4% | 未针对 SUNRefer 微调 |
| Omni3D（附录 B.1） | 整体 AP_I 26.7% | 33.6% | 加深度不是每个子集都提升，KITTI 21.8%→21.5% |
| RoboTwin 2.0 C2C / LIBERO（表 6） | Qwen3.5-4B 初始化：52.1% / 97.3% | ArcheOne-3D 初始化：56.3% / 97.5% | 同用 StarVLA-OFT 训练与评测设置；C2C 为训练和评估都用清洁场景 |

域内评测剔除了基准中来自 COCO 训练切分的约 44.9% 图像。操作的 +4.2 个百分点是 **下游策略仿真**成绩，不是定位 AP 或真机结果。

## 工程实践

- [官方固定版源码](https://github.com/ArcheOne-AI/ArcheOne-3D/tree/5cbae5455c8fc405d8db56cdc5709cbbb89a952c) 提供推理、训练与评测脚本。发布了推理权重与独立评测集，但完整训练数据仍标为待发布。不可把评测集当训练集，也不要把仓库代码许可套到示例原图。
- 入口 `scripts/inference.py` 的 `--type` 只有四个值：0 为像素框、1 为像素点、2 为类别、3 为自然语言；四类自然语言任务并未分别暴露为 CLI 类型。`--depth` 接收与 RGB 对齐的毫米深度，输出框是米。可用 `python scripts/inference.py --list-examples` 查看 21 个样例；这里只核对了样例列表，未运行模型推理。

### 源码运行时序图

按固定提交的 `scripts/inference.py`、`inputs.py` 与 `ModelBackend.generate` 静态梳理；不是延迟实测。

```mermaid
sequenceDiagram
    participant U as 调用者
    participant I as inference.py
    participant C as WildCamera
    participant M as ModelBackend
    U->>I: RGB 和提示，可选毫米深度
    I->>I: 校验原图像素范围与深度形状
    I->>C: 估计单张图相机内参 K
    C-->>I: K
    I->>M: 传入 messages、图像路径、内参与提示坐标
    M-->>I: 自回归生成的框文本
    I->>I: 解析并过滤非法框，投影框角点
    I-->>U: prediction.json 和 overlay.png
```

## 结论

深度主要消解单目尺度与距离歧义；统一训练让同一接口能处理类别、位置和语言指代。复现先用同一张图跑 RGB 与 RGB-D，核对框的坐标、距离和朝向，再决定是否做 VLA 迁移。

## 局限与风险

低误差的中心不代表尺寸和朝向都准确；两种 AP 要分开。相机估计内参、深度配准与单位错误会影响落地。抓取需要另做碰撞、可达性与接触验证，论文未证明真机表现。

## 关联页面

- [目标检测](../methods/object-detection.md)：区分传统 2D/3D 检测与指令驱动定位。
- [机器人视觉感知](../methods/robot-visual-perception.md)：把三维框视为感知输出，并明确相机到机器人坐标的转换。
- [RoboTwin](robotwin.md)：对照 VLA 下游操作的仿真评测边界。
- 三维检测框进入操作策略前，复核从相机坐标到任务坐标的变换。相关接口见[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)。

## 参考来源

- [论文和官方材料通读记录](../../sources/papers/archeone-3d-arxiv-2612-19038.md)
- [官方项目页](https://archeone-ai.github.io/ArcheOne-3D/) · [模型权重](https://huggingface.co/ArcheOne-AI/ArcheOne-3D) · [评测集](https://huggingface.co/datasets/ArcheOne-AI/ArcheOne-3D-Bench)

## 推荐继续阅读

先看原文 §4 和附录 A 定位输入输出接口，再看表 3、4、6 判断 RGB-D 和策略迁移是不是各自值得做。
