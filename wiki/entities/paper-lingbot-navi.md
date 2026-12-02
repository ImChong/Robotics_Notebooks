---
type: entity
status: complete
updated: 2026-12-02
project_id: lingbot-navi
arxiv: "2611.35914"
project: https://technology.robbyant.com/lingbot-navi
code: https://github.com/Robbyant/lingbot-navi
tags: [paper, navigation, spatial-memory, flow-matching, robbyant, ant-group]
original:
  - ../../sources/papers/lingbot_navi_arxiv_2611_35914.md
sources:
  - ../../sources/papers/lingbot_navi_arxiv_2611_35914.md
  - ../../sources/sites/lingbot-navi.md
  - ../../sources/repos/lingbot-navi.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/lingbot-map.md
  - ./paper-lingbot-map-v2.md
summary: "LingBot-Navi 用局部重建得到的 3D 视觉 token 复用探索记忆，联合完成目标定位、相机重定位和场景级路径预测，再由局部规划器执行。"
---

# LingBot-Navi：具备空间记忆的场景感知导航（Scene-aware Navigation with Spatial Memory）

## 一句话定义

把此前看到的场景表面存成「三维位置 + 语义视觉特征」，让机器人跨请求查找目标、重定位与生成路径，而不必每次从零探索。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ViT | Vision Transformer | 为记忆帧与当前图像编码视觉特征 |
| VLM | Vision-Language Model | 基于 Qwen3.5-4B，结合指令与空间记忆推断 |
| 3DGS | 3D Gaussian Splatting | 数据集中的重建场景颜色渲染表示 |
| SR | Success Rate | 成功率；单请求和整段任务链口径不同 |
| SPL | Success weighted by Path Length | 按路径长度加权的成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 蚂蚁集团（Ant Group / Robbyant） |
| 作者 | Huanhang Hu、Xiao Li、Lingyuan Yang、Tong Wang 等；Yangyan Li 为通讯作者，Xinghe Li 为项目负责人 |
| 论文 | arXiv:2611.35914v1，2026-11-26 |
| 数据 | 7 类真实场所、511 个重建场景、超过 103,000 m² 已建图可通行地面；475 训练场景、36 测试场景 |
| 开放情况 | 公开推理与评测代码和两套模型权重；完整版 HF 数据需同意访问条款，36 场景测试版可匿名获取 |

## 为什么重要

在同一场地连续接单时，上一次经过的通道或看到的目标可能在后续请求才有用。LingBot-Navi 把这类信息作为可读写的长期场景状态，而不是把过去所有图像无限堆进当前对话。与此同时，地图质量、目标定位和路径跟踪仍是三个独立的失败来源。

## 核心机制

1. **建记忆。** 冷启动依赖占用地图引导初始探索。同一个冻结 ViT 为历史画面和当前画面提取特征；历史 patch 附在重建表面三维位置上，形成空间 token。使用短序列重建局部一致块，不先做外部全局对齐再融合点云。
2. **跨块查询。** 每个块保留局部坐标；模型内部预测块间相对位姿，输出统一以参考块坐标表达。控制器仍需对齐里程计与记忆坐标、确定尺度。因此「无需预先全局对齐」不是「不需要坐标变换或尺度信息」。
3. **检索与路线。** VLM 给出目标中心和用于到达检查的观察位姿；也可以根据当前图像重定位。轨迹头将当前位置与目标视点连成直线初值，再以记忆和请求为条件用流匹配联合修整中间路点。此处端到端指场景级路径预测，不是直接输出底盘控制。
4. **执行与更新。** 局部规划器用最新观测跟随路点。若记忆未找到目标，可先找下一探索前沿并更新记忆；到达复核发现物体移动时，可按条件清理过时证据并有限重试。候选歧义澄清属于初步能力。

```mermaid
flowchart TD
    sensor["历史与当前图像"] --> cold{"可用空间记忆？"}
    cold -->|无| explore["占用地图引导初始探索"]
    explore --> blocks["短序列重建与表面视觉 token"]
    blocks --> memory["保留局部坐标的空间记忆块"]
    cold -->|有| memory
    memory --> model["导航 Transformer：跨块对齐与融合"]
    request["语言请求、当前图像"] --> model
    model --> retrieve{"能否落地目标？"}
    retrieve -->|否| frontier["选择探索前沿"]
    frontier --> blocks
    retrieve -->|是| flow["流匹配轨迹头：从直线初值修整路点"]
    flow --> local["局部规划器跟踪与到达复核"]
    local --> update["新观测写回并检查陈旧证据"]
    update --> memory
```

## 评测结果与对比

| 场景级导航设置 | GOAT-Bench 全集请求 SR / SPL | LingBot-Navi 全集请求 SR / SPL |
|---|---:|---:|
| Map 1.0 重建 + 学习型局部规划 | 36.61% / 18.98% | 23.93% / 12.06% |
| Map 2.0 重建 + 学习型局部规划 | 40.76% / 20.87% | 26.28% / 14.03% |

数据来自论文表 3。两版重建使用同一套由 Map 1.0 记忆训练的导航权重；初始探索及重建接入仍使用评测提供的几何/里程计条件，并非纯 RGB 无辅助的真机全闭环。表 13 同一 Map 2.0 设置的**整段全部请求成功率**仅为 5.28% 和 0.56%。公开数据来自真实采集，以上成绩是重建环境评测，不能称为真机成功率。

在匹配的 GOAT-Bench 子集上，用模拟器深度、位姿和寻路做**目标预测**时是 68.60% SR（MSGNav + GPT-4o 为 58.24%）；它不是上表的**动作生成**口径。作者的 GPT-6 Astra 对比还存在初始探索、自身位姿获得方式与停止容差差异；Navi 并非在所有指标或协议都领先。

## 结论

跨请求复用空间证据有价值，但识别目标只是导航第一步，应分拆检查目标、定位、路点和实际运动。

- 初次建图耗时与再次接单耗时应分开统计，不把前置探索成本藏在请求指标里。
- 对移动目标单测到达复核，保留陈旧记忆和重试的失败分类。
- 对同一任务区分请求 SR、整段 SR、路径效率与实机避障；切换重建器时固定导航权重再比较。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant B as examples.build_spatial_memory
    participant M as examples.memory_builder
    participant D as examples.demo
    participant N as LingBotNavi
    participant L as LocalPlanner
    participant G as GaussianScene
    B->>M: produce_v1_blocks 处理 3DGS 与已录相机轨迹
    M-->>B: memory.npz 与 scene.json
    D->>N: from_pretrained 后 predict，任务为 localization
    N-->>D: predicted_poses 写入 result.json
    D->>N: predict，任务为 coordinate，复用定位结果
    N-->>D: 返回参考块坐标下的路径
    opt execute-navigation 演示
        D->>G: 在资产坐标渲染当前视图
        D->>L: 结合当前观察、位姿和预测路径，生成动作
        L-->>D: 转向、前进或停止
        D->>G: 运动学更新后再次渲染
    end
```

对应[固定版本源码](../../sources/repos/lingbot-navi.md)。示例的执行视频走运动学更新，不包含碰撞物理；本条目只核验源码和调用路径，未运行 GPU 或实机任务。

## 工程实践

先用官方预计算的 `memory.npz` 独立验证定位和坐标导航，再用相同的地图与请求比较局部规划器。迁移到实机时，单独检查首块坐标、里程计对齐和实际净空，不以 3DGS 演示视频替代碰撞测试。

## 局限与风险

- 地图块错配、相机定位漏报、目标识别不完整、路点偏离和局部净空不足都会导致失败。导航模型预测可行路线，不提供安全保证。
- 数据卡包含 360 条静态任务序列、150 条动态链（合计 2,602 条请求）；动态版本与静态评测不能混读。第三方场景内物件按清单单独授权。
- 公开推理、评测和权重不等于完整训练流程可复现；使用完整版数据前核对访问条款和非商业许可。

## 关联页面

- [视觉–语言导航](../tasks/vision-language-navigation.md)：区别语言指定物体目的地和逐条路线指令。
- [机器人导航工作流](../methods/robot-navigation-workflow.md)：区分全局路径、局部执行和到达验收。
- [LingBot-Map 方法](../methods/lingbot-map.md) · [LingBot-Map 2.0](./paper-lingbot-map-v2.md)：为导航提供几何，不直接生成导航目标。

## 参考来源

- [论文全文归档](../../sources/papers/lingbot_navi_arxiv_2611_35914.md)
- [项目页及数据入口](../../sources/sites/lingbot-navi.md)
- [固化官方推理与评测源码](../../sources/repos/lingbot-navi.md)

## 推荐继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2611.35914v1)：§3 各阶段坐标、§4 表 3 和附录 B 的评测约束。
- [官方测试集](https://huggingface.co/datasets/robbyant/LingBot-Navi-Test)：动态放置、任务与可视目标区域。
