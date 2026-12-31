---
type: entity
project_id: nuinstruct
arxiv: "2401.00988"
project: https://github.com/xmed-lab/NuInstruct
status: complete
updated: 2026-12-30
tags: [paper, hkust, huawei, sysu, autonomous-driving, benchmark, multimodal, dataset]
summary: "NuInstruct 从 nuScenes 六视角时序标注通过 SQL 式任务检索生成 91,355 问答，覆盖感知、预测、风险与规划解释；BEV-InMLLM 将指令感知的 BEV 特征注入多视图语言模型。"
original: ../../sources/papers/nuinstruct-arxiv-2401-00988.md
sources:
  - ../../sources/papers/nuinstruct-arxiv-2401-00988.md
  - ../../sources/repos/nuinstruct.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-visual-perception.md
  - ../methods/object-detection.md
  - ./paper-drivemm.md
---

# NuInstruct / BEV-InMLLM：多视角时空驾驶理解基准

## 一句话定义

把带时序和位姿的真实驾驶场景标注变成可查询数据库，按感知→预测→风险→规划解释的逻辑产生多视图视频问答，并用指令感知的鸟瞰特征增强语言模型的空间理解。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| AD | Autonomous Driving | 自动驾驶 |
| BEV | Bird's-Eye View | 统一鸟瞰坐标特征 |
| MLLM | Multi-modal Large Language Model | 多模态语言模型 |
| SQL | Structured Query Language | 基于结构化标注检索任务标签 |
| MAE | Mean Absolute Error | 回归误差 |
| mAP | mean Average Precision | 风险目标定位检测指标 |

## 核心信息

- **论文：** [arXiv:2401.00988v1](https://arxiv.org/abs/2401.00988v1)，2024-01-02；CVPR 2024，[正式论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Ding_Holistic_Autonomous_Driving_Understanding_by_Birds-Eye-View_Injected_Multi-Modal_Large_Models_CVPR_2024_paper.pdf)，[补充材料](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Ding_Holistic_Autonomous_Driving_CVPR_2024_supplemental.pdf)。
- **作者：** Xinpeng Ding、Jianhua Han、Hang Xu、Xiaodan Liang、Wei Zhang、Xiaomeng Li。
- **机构：** 香港科技大学、华为诺亚方舟实验室、中山大学。
- **数据仓库：** [xmed-lab/NuInstruct](https://github.com/xmed-lab/NuInstruct)；无完整 BEV-InMLLM 训练/推理/评分源码或模型权重。基础图像需另取 [nuScenes](https://www.nuscenes.org/)。

## 为什么重要

单一前向相机问答通常无法检验后侧目标、多时刻运动与地图距离。该基准让摄像头视角、时间与空间关联成为显式任务要求；不过从标注检索得到的风险或下一时刻动作，并非独立反事实安全规划或车辆闭环验收。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["nuScenes 六路图像、轨迹与标注"] --> B["Scene / Frame / Ego / Instance 四张表"]
    B --> C["采样过去、当前、未来关键帧"]
    C --> D["感知与预测任务 SQL"]
    D --> E["风险及规划解释 SQL"]
    E --> F["模板或 GPT-4 生成问答，人工或 LLM 复核"]
    A --> G["三帧多视角视频"]
    G --> H["MV Q-Former"]
    A --> I["冻结 BEV 提取器"]
    I --> J["指令 tokens 加 BEV queries"]
    H --> K["交叉注意力残差注入"]
    J --> K
    K --> L["语言模型输出"]
    L --> M["MAE / Accuracy / mAP / BLEU"]
    F --> M
```

数据生成使用目标位置、相对坐标、速度、车道与跨帧实例 ID；未来标注用于监督，应与测试时已观测帧严格区分。原文 850 段视频、11,850 个关键帧（2Hz 标注），55,204 不同实例出现295,828次，生成91,355条 QA。论文按视频7.5:1.5:1.5拆分；不能把 QA 数视为独立场景数。仓库固定版本实际发布验证15,046条、测试16,129条（本次独立逐条解析）；训练文件为286,795,346字节 LFS 对象指针，本次未下载该对象。

| 四类任务 | 子任务 | 指标 |
|---|---|---|
| 感知 6 | 距离、速度、数量、最近对象、状态、同道路 | MAE / Accuracy |
| 预测 4 | 自车/其他对象下一时刻位移、状态 | MAE / Accuracy |
| 风险 6 | 接近、变道、迎面、横穿、超车、制动 | mAP |
| 规划解释 1 | 基于风险与预测给下一步行为和理由 | BLEU |

发布标签另含 risk-non（无风险负例），不是新增第18项任务。预测中的自车/他车 motion 和 status 在论文表3中分别合并报告。

BEV-InMLLM 在预训练 BLIP-2、MiniGPT-4 或 Video-LLaMA 上加入多视角 Q-Former，将拼接的各路视觉序列压为32个视图 queries；从冻结 BEV 特征提取器得到鸟瞰特征，指令 tokens 与32个 BEV queries 共同查询，再用交叉注意力的残差注入未压缩的多视图视觉序列（见论文式4及表6d）。6相机、每路3帧、224×224 输入、BEV 200×200，作者训练20 epochs、AdamW 初始1e-4；冻结主干，仅训练适配器及增设模块。

## 源码运行时序图

不适用：官方仓库为数据发布，只有 README、标注与图示，无作者模型运行脚本。上述为论文模型流程，不能假装已验证代码执行链。

## 实验评测与对比

| MiniGPT-4 系列同一训练集微调 | 距离 MAE↓ | 预测位移 MAE↓ | 风险接近 mAP↑ | 规划 BLEU↑ |
|---|---:|---:|---:|---:|
| MiniGPT-4 + ST-Adapter | 30.2 | 8.7 | 7.8 | 26.3 |
| MV-MLLM | 28.6 | 7.2 | 15.5 | 32.3 |
| BEV-InMLLM | 23.6 | 4.2 | 17.3 | 35.6 |

表5全模型的 Whole 22.2 vs Base 12.4（+9.8分），去视频21.0、去多视角21.6、去BEV20.1。表6b 指令 token 使 spatial MAE15.3→13.9、Whole20.1→21.5；64 BEV queries 较32仅 +0.1 Whole。表3个别指标并非全部改善（Video-LLaMA分支数量2.4→4.2、状态19.6→19.0）。不能将“9% improvement”解读为每项成功率或实际道路安全概率。

## 工程实践与局限

- 生成标签涉及启发式 SQL 伪代码与阈值、模板/GPT-4、人审或模型审查，非全部人工重新标注；原文附录 Algorithm 2、11 等伪代码有疑似不一致的比较条件，不能在未取得实际生成器的情况下按字面复刻并声称一致。
- 验证和测试文件各有18种字符串标签（含无风险负例），公开训练档案未独立获取；README 字段 `img_path/sample_list` 与实际 `img_paths/sampe_list` 不一致，加载应以真实 schema 为准。
- 作者明确局限为缺少交通灯信息及3D目标检测任务；风险目标是图像相机框，不是3D检测。实验为离线语言问答、检测、数值和描述指标，不包含控制指令下发、碰撞率、驾驶闭环成功、真实道路可靠性或独立模型复现。论文不等同开源模型；根仓库无 LICENSE，nuScenes 许可及各基础模型另核对。

## 结论

NuInstruct 建立多视角驾驶认知评测任务链，BEV 注入提供空间先验；把模型的场景理解与结果层行动验收分开。在固定数据版本与评分器上比较，不和 [DriveMM](./paper-drivemm.md) 的增强数据、聚合分数口径混算。

## 关联页面

- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [目标检测](../methods/object-detection.md)
- [DriveMM](./paper-drivemm.md)：同为自动驾驶 MLLM，使用 NuInstruct 并增强、重标准化其 QA。
- [具身模型测评纵深](../../roadmap/depth-embodied-eval.md)：Stage 1 认知层，不替代闭环。
- 按认知层拆分感知、预测、风险与规划解释的问答指标。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [原文通读](../../sources/papers/nuinstruct-arxiv-2401-00988.md)
- [官方数据仓库核查](../../sources/repos/nuinstruct.md)

## 推荐继续阅读

- [论文 PDF 和附录](https://arxiv.org/pdf/2401.00988v1)
- [标注 schema](https://github.com/xmed-lab/NuInstruct)
