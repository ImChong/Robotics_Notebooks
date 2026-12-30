---
type: entity
project_id: stsbench
arxiv: "2506.06218"
project: https://lrp-ivc.github.io/STSBench/
code: https://github.com/LRP-IVC/STSBench
status: complete
updated: 2026-12-30
tags: [paper, amazon, evaluation, autonomous-driving, spatiotemporal-reasoning, vision-language-models, benchmark]
summary: "STSBench 是从真实感知标注自动挖掘时空场景、人工复核正负事件并生成选择题的框架；nuScenes实例STSnu含43种场景971条问题，DriveMM 44.07%宏平均，测量离线认知而非道路闭环安全。"
original: ../../sources/papers/stsbench-neurips-2025.md
sources:
  - ../../sources/papers/stsbench-neurips-2025.md
  - ../../sources/sites/stsbench-project.md
  - ../../sources/repos/stsbench.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-visual-perception.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-drivesink.md
---

# STSBench / STSnu：驾驶多模态模型时空场景评测

## 一句话定义

STSBench 是借助已有传感器真值标注自动挖掘交通互动、人工核验正负事件并构造多选项问答的评测生成框架，STSnu 是落在 nuScenes 验证集的具体实例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| STS | Spatio-Temporal Scenario | 时空场景 |
| VLM | Vision-Language Model | 视觉语言模型 |
| MC | Multiple Choice | 选择题 |
| HD map | High-Definition Map | 高精地图 |
| FPS | Farthest Point Sampling | 最远点采样（非帧率） |
| IMU | Inertial Measurement Unit | 惯性测量单元 |

## 核心信息

| 项目 | 信息 |
|---|---|
| 作者 | Christian Fruhwirth-Reisinger、Dušan Malić、Wei Lin、David Schinagl、Samuel Schulter、Horst Possegger |
| 机构 | 格拉茨工业大学视觉计算研究所、Christian Doppler嵌入式机器学习实验室、林茨约翰开普勒大学机器学习研究所、Amazon（署名作者明确工作独立于其Amazon任职） |
| 发表 | NeurIPS 2025 Datasets and Benchmarks，DOI 10.52202/085713-4907；[arXiv:2506.06218](https://arxiv.org/abs/2506.06218) |
| 官方资源 | [项目页](https://lrp-ivc.github.io/STSBench/)、[代码](https://github.com/LRP-IVC/STSBench) MIT、[STSnu 元数据集](https://huggingface.co/datasets/ivc-lrp/STSBench) CC BY-NC-SA 4.0 |

## 为什么重要

单帧语义识别或开放式规划误差无法独立判断模型理解了跨相机、跨时间的交通互动。STSBench 将任务定义为带明确定义和指定实体的选择题，重点分析自车、其他交通参与者以及第三方互动。它依赖已标注感知和交通地图，适用于基准生成，不是无真值自动驾驶算法。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["nuScenes 验证集关键帧及真值"] --> B["场景定义与候选负例目录"]
    B --> C["规则挖掘并入 SQLite"]
    C --> D["遮挡、距离与空间覆盖采样"]
    D --> E["Rerun 多模态可视人工验证"]
    E --> F["确认正例和剔除共现负例"]
    F --> G["模型适配 Prompt 与随机选项"]
    G --> H["离线答案字母"]
    H --> I["场景子类与4类宏平均"]
```

自动规则利用轨迹、车速、3D框、类别、车道与道路地图。过多样例子类优先筛选第一帧可见至少30%、30m内参与者、XY 最远点采样，每类最多约50；规则候选不得直接当有效题。三名驾照持有者多数确认正例、全体同意的负例才保留。默认五选一，可随机抽取及打乱负例；新增数据集需适配标注和传感器外参，不保证跨域迁移。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户与 nuScenes 数据
    participant X as nuscenes_extractor.py
    participant DB as SQLite nuScenes.db
    participant M as mine_maneuvers.py
    participant D as downsample_maneuvers.py
    participant V as verify.py 和 Rerun
    participant Q as vqa_extractor
    participant E as eval 模块
    U->>X: dataroot 与 db_path
    X->>DB: 帧、轨迹、地图与自车速度
    M->>DB: 挖掘正场景与候选负例
    D->>DB: 可选下采样
    V->>DB: 人工接受和修订
    Q->>DB: 查询已核验正负例
    Q-->>U: 模型专用提示 JSON
    U->>E: 对应输入和模型输出
    E->>DB: 匹配 maneuver id
    E-->>U: 四组及总体宏平均
```

模型提示生成支持 HF、文本 LLM、InternVL、Qwen、Senna、OmniDrive、DriveMM；仓库提供部分推理入口（LMDeploy、Ollama/API），训练和完整模型权重需从各上游取得，不能视为独立闭环可部署软件。

## 实验及指标

150段 nuScenes validation → 4,790候选 → 1,188送审 → 971最终问题，共43种场景。HF 固定 JSON 公开文件独立解析确认971条、43种场景、文件 SHA256 与 LFS 元数据吻合，四组分布 Ego102 / Ego-to-Agent120 / Agent391 / Agent-to-Agent358。不计独立轨迹/传感器帧，只按问题统计。55%单视角、30%双、11%三、4%四视角；不是每题都需要跨相机。

三名核验者平均4.78h/人（论文主文），Fleiss κ正0.87743、负0.97742，1,017/1,188多数同意，之后确保负例。代码评估先同场景子类平均，再类别平均，然后四组等权平均；与将971条直接微平均不同。主文表2是五次随机负选项的均值±标准差。

| 模型（输入不同） | Ego | Ego-to-Agent | Agent | Agent-to-Agent | 总体 |
|---|---:|---:|---:|---:|---:|
| GPT-4o（GT轨迹文本） | 58.93 | 75.15 | 44.03 | 42.97 | 55.27±2.0 |
| InternVL2.5-8B（选视角帧） | 38.43 | 44.58 | 47.19 | 43.81 | 43.50±3.6 |
| Qwen2.5-VL-7B（选视角帧） | 37.37 | 42.36 | 35.87 | 37.84 | 38.36±1.8 |
| Senna-VLM（多视角视频） | 8.81 | 44.44 | 26.10 | 31.45 | 27.70±2.7 |
| OmniDrive（多视角输入） | 24.40 | 42.97 | 23.78 | 26.15 | 29.33±2.2 |
| DriveMM（多视角视频） | 47.79 | 61.83 | 38.70 | 27.95 | 44.07±2.8 |

选项数从 2 增到 8 时准确率下降、方差增加，反映分数对题面设置的敏感性。

## 与其他工作对比

- 原论文中，DriveMM 在自车相关互动上得分较高，在第三方互动上低于 InternVL2.5-8B。GPT-4o 一行输入的是真值轨迹文本，提供理想感知条件下的对照。
- DriveSink 用另一轮 DriveMM 评测衡量视觉 token 压缩，基线为 42.53，保留 10% token 时为 42.43。这一组结果按该轮基线计算相对保留率。[DriveSink](./paper-drivesink.md)

## 工程实践与局限

- 原始论文 NeurIPS 正式版18页及独立45页附录（场景目录、伪代码、核验、细分类指标和模型提示）已核对。代码MIT，数据卡 CC BY-NC-SA4.0；HF 仅元数据及相机/LiDAR 路径，影像不是随12.53MB JSON下载，需合法取得 nuScenes。
- 固定源代码29个 Python AST均通过，从 eval/eval.py 提取首字符大小写无关判分函数对5例通过；非完整环境运行，依赖尚需为评分 PrettyTable、API/OpenAI客户端、LMDeploy等按官方工具补装。
- 公开驾驶场景集中 Boston/Singapore，较少紧急及实际事故等安全关键工况。下采样有意移除部分难感知远距离遮挡对象；五选一其排除策略和字母分布可能带来偏差。
- 没有模型道路安全、闭环碰撞率或机器人控制实时评估；应分开验收真实感知、推理、控制和安全。

## 结论

STSBench 把场景级时空推理的自动挖掘、标注核验和评测分离，方便对比驾驶语义模型。

- 固定原始场景与模型输入协议、负选项数和随机种子。
- 同时报总体宏平均、四组得分、每类样本数及失败例。
- 不把 GT 轨迹条件与真实图像输入的结果混称感知性能。
- 数据和上游传感器文件各自许可；独立验证压缩对长尾场景的影响。

## 关联页面

- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [具身智能体测评](../methods/embodied-agent-benchmarking.md)
- 将 STSnu 用于离线时空认知评测，驾驶执行另选闭环指标。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [DriveSink](./paper-drivesink.md)
- [模型架构纵深](../../roadmap/depth-model-architecture.md)

## 参考来源

- [STSBench 正式论文及附录](../../sources/papers/stsbench-neurips-2025.md)
- [官方项目页与数据](../../sources/sites/stsbench-project.md)
- [官方源码核查](../../sources/repos/stsbench.md)

## 推荐继续阅读

- [NeurIPS 正式发表页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d7b7c2ff14a479d574b971fd8a36f3e4-Abstract-Datasets_and_Benchmarks_Track.html)
- [STSnu 数据](https://huggingface.co/datasets/ivc-lrp/STSBench)
