---
type: entity
project_id: openhumaniom
project: https://logosintelligence.ai/research/openhumaniom/
code: https://github.com/LogosIntelligenceLab/OpenHumaniom
weights: https://huggingface.co/jasonzhango/OpenHumaniom-base
dataset: https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data
tags: [robotics, humanoid, vla, wam, world-action-model, loco-manipulation]
status: complete
updated: 2026-12-31
summary: "OpenHumaniom 用四阶段跨本体视频与动作预训练、Qwen3.5语义条件与LTX三流生成器，输出未来视频和动作；配套独立WBC完成数据采集与低层控制。"
original:
  - ../../sources/sites/openhumaniom.md
sources:
  - ../../sources/sites/openhumaniom.md
  - ../../sources/repos/openhumaniom.md
  - ../../sources/repos/humaniom-motion.md
related:
  - ../methods/vla.md
  - ../tasks/loco-manipulation.md
  - ./humaniom-wbc.md
---

# OpenHumaniom：以人形机器人为核心的跨本体基础模型

## 一句话定义

统一人、机器人和机械臂的物理状态与动作语义，将视频生成、视觉语言理解及两个动作专家联合训练，微调后生成适配目标本体的参考动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World–Action Model | 联合未来观测与行动预测 |
| VLM | Vision–Language Model | Qwen3.5 对任务和多相机图像编码 |
| VLA | Vision–Language–Action | 上层策略从观测预测动作 |
| UMI | Universal Manipulation Interface | 人类采集与机器人末端表示的接口 |
| SMPL | Skinned Multi-Person Linear | 跨人体/本体统一骨架及坐标约定 |
| VQA | Visual Question Answering | 子任务与场景问答监督 |
| RTC | Real-Time Chunking | 接续旧计划与新动作后缀 |
| WBC | Whole-Body Control | 独立高速跟踪控制器 |
| TCP | Tool Center Point | 机械臂末端参考点 |
| ID / OOD | In-Distribution / Out-of-Distribution | 分布内和扰动泛化评测 |

## 为什么重要

人类视频能扩展场景与交互数据，但未经几何对齐的姿势不能直接下发机器人。该系统将人类视频恢复运动、跨本体策略学习、全身参考采集与真机控制分开，使动作空间和执行系统的边界可以明确验收。

## 主要技术路线（核心机制）

Qwen3.5-0.8B 提供图像、语言语义，24 个投影桥接对应 LTX 生成器前24层，生成器共28层。视频流预测未来潜变量，操作和全身动作专家通过共享注意力协调，非对称设计限制动作噪声干扰视频。OmniVGGT 源几何特征训练时监督当前帧空间对齐；视频、动作及 VQA 各权重1，3D项0.1。统一动作槽位映射局部坐标与单位，缺标签时用 mask，不把空位当真实零值。

```mermaid
flowchart LR
  A["人类第一视角视频"] --> B["Humaniom-Motion 时序重建与置信度筛选"]
  C["UMI 与机器人演示"] --> D["统一 SMPL 运动槽位与有效掩码"]
  B --> D
  D --> E["四阶段预训练：视频、人类、UMI、机器人"]
  F["多视角图像与任务"] --> G["Qwen3.5 语义条件"]
  E --> H["LTX 视频流 + 操作专家 + 运动专家"]
  G --> H
  I["目标本体当前状态"] --> H
  H --> J["未来视频与动作块"]
  J --> K["本体适配、RTC 与 WBC"]
  K --> L["机器人执行和反馈"]
```

### 数据配方和公开度

| 阶段 | 作者报告数据时长 |
|---|---:|
| 纯视频动态 | 66,148 h |
| 人类交互动作 | 29,902 h |
| UMI / 手持 / 外骨骼 | 12,950 h |
| 跨本体机器人 | 43,664 h |

四阶段显示合计152,664小时；官方 CSV 实际116行、152,677.029小时（115公开/派生源加1自采），差13.029小时，未明确去重及差异来源。100余种本体、70余末端接口为训练覆盖范围，不代表基础权重可直接在所有机器人上运行。公开 HF 数据示例是 MIT repo（API 159,979,171,149 bytes、7683文件，README仅许可头），未下载全部，不将其等同于全部预训练或21.79小时真机演示。

### Humaniom-Motion 人类视频管线

配套 GitHub README 和 Hugging Face 代码可核实：单目 RGB → 61帧窗口、52 stride → 时序和手腕专家估计3D全身22点、每手21点及相机参数 → 镜头段对齐 → 过滤与导出。以原始 frame_index 关联 body/left/right 三条轨；不同轨过滤后长度可不同。手部与全身有分部位掩码，body 可有效而手无效。后续帧参与筛选，不能当实时 causal SMR；图像置信度不是触觉真实力。15个训练源、CSV 10,015.289h。博客 H100 标注吞吐 >500 FPS，README 旧版同模型 warm-up 后 H100 373.5FPS（48,575帧，BF16 batch4，14.53GiB，不含保存/渲染/编译）协议不同；99.87%身体有效帧、82.8%手部旧标注保留不是精度。

### 真机动作接口：G1 与 RTC

官方 G1 部署文档工作站 (GPU) 接收三路RGB、State44 和指令，输出 [48,48] 30Hz reference。State44 零基：双臂0–13、双腿14–25、腰26–28、root roll/pitch 29–30、Euler yaw rate31、Revo2 双手32–43；yaw rate 由姿态和本体角速度计算，非直接陀螺 z 分量。Pose48：0–1 root相对XY、2绝对高度、3–6相对航向WXYZ quaternion、7–18双腿、19–21腰、22–35双臂、36–47双手。运动专家0–21，操作专家22–47；36维身体参考送 WBC 转29个关节目标，12维手部另执行。Base 的289动作=218+71、358状态是无目标本体归一化的预训练接口，不能当此部署向量。

每块48×30Hz/16×10fps 都覆盖1.6s；不同模型评测用80动作@50Hz仍1.6s。RTC训练 ACone 6–12前缀、UR-Sharpa 8–16、G1 15–25（源码文档），有效后缀计损失。ACone 的6步=200ms、平均推理109.90ms（约3.30控制周期），不能将这数当 G1 真实延迟/实时50Hz保证；G1 在线配置连续RTC提交19帧，参考30Hz，板端50Hz，离线仿真 PD500Hz。博客 5步优化中位779.73→217.88ms；同权重两步采样均值229.01→159.51ms，进一步当前帧VAE编码109.90ms（RTX PRO 5000 Blackwell 48GB），不是同一统计量的直接相减。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant T as G1 demo_split / board
  participant S as deployment model_server unified
  participant L as g1_policy load_policy
  participant M as UnifiedQwen35LTXMoEModel
  participant W as LogosDeploy v1.3 WBC
  T->>S: 发送三相机 State44 和任务
  S->>L: 模型规格与 checkpoint 校验
  L->>M: 准备条件并生成动作序列
  M-->>S: 去噪后的归一化动作
  S-->>T: 解码 Pose48 参考块
  T->>W: 对齐的身体参考
  W-->>T: 实测反馈下的关节目标
```

图对齐 `deployment/robots/unitree_g1/demo_split.py`、`deployment/model_server/unified.py:run_server`、`humaniom/serve/loaders/g1_policy.py`、`humaniom/serve/g1_contract.py` 及部署指南（loader 在服务初始化时加载模型，非每次请求重载；图为接口主干）。训练入口 `humaniom.training.entrypoint`、统一 trainer。实际代码下载后仅执行 NumPy 接口检查 6/6，未运行大模型。

## 实验与评测

| 范围 | 作者报告 | 条件 |
|---|---|---|
| G1 家事5项 | 83.33%，对照 GR00T N1.7 34.67%、π0.5 27.33%、λ0 52.67% | 联合实机微调，各任务3轮×10次，约125/150成功 |
| 动态抓取 | 94.67%（约71/75），π0.5 88%，VPP2 0% | 双机械臂部署配置，3轮×25次 |
| 双手灵巧 | 擦板73.33%、分杯66.67%、软物76.67% | 真机3轮×10次 |
| 指令执行 | 接近90.28%、完成75.00% | 3轮×24次 |
| SIMPLE | 93.3% / 82.5% | 6任务分别训练 / 16任务联合 |
| HumanoidArena | 82.38% / 跌倒6.19% | SONIC 七任务联合，仿真 |
| HUMANO ID / Plus OOD | 49.36% / 37.34% | 100任务共1234/2500 与6535/17500；本地评测、未正式上榜 |

四种实机配置、19类任务21.79h，为后训练所采示范时长；G1 12.44h。统一槽位机器人-only 62.00→68.67真机成功，混训74%，先人后机器人83.33%；这是作者消融，非普适因果保证。HUMANO OOD 相机0.20%、传感0.08%，分别仅5/2500与2/2500；公开卡记录 ID 37重复记录（5冲突，取 first）、OOD 489普通渲染与17,011快速渲染，未证明等价；打包策略未二次完成整库验证。

## 工程实践

- 基座权重 Apache-2.0，16文件共11.18GB约10.41GiB，仅权重就超过8GB；RTX3070 8GB不适合直接 BF16 全驻留。
- 已发布源码与 base/sim权重、公开数据示例，**未确认公开真机最终上层checkpoint**，需用目标数据微调和完整校验；工作站和板端的摄像机几何、State44/ Pose48一致。官方模型卡明确 base 零初始化输出投影，不可部署。
- 尺度、时序与有效掩码相关字段不应靠猜测补全；评估相机、状态、真机延迟分项并与仿真条件区分。

## 局限与风险

博客完整可读，独立论文尚未公开。代码和相关卡虽公开，未下载完整大模型、完整训练数据或实际运行训练/推理/硬件，真机及评测数字为作者报告。不同机器人与模式的输出空间不同，不能以 WBC 独立成功率代替上层任务成功率。动作重叠不消除观测或通信时延。

## 关联页面

- [VLA](../methods/vla.md)
- [移动操作](../tasks/loco-manipulation.md)
- [Humaniom-WBC](./humaniom-wbc.md)
- [WAM 纵深](../../roadmap/depth-wam.md)

## 参考来源

- [OpenHumaniom 技术博客核读](../../sources/sites/openhumaniom.md)
- [源码与发布 checkpoint 核对](../../sources/repos/openhumaniom.md)
- [Humaniom-Motion 实际推理入口](../../sources/repos/humaniom-motion.md)
- [HUMANO-Joint 作者模型卡](https://huggingface.co/jasonzhango/OpenHumaniom-HUMANO-Joint)

## 推荐继续阅读

- [官方技术博客](https://logosintelligence.ai/research/openhumaniom/)
- [固定版模型架构文档](https://github.com/LogosIntelligenceLab/OpenHumaniom/blob/4c7876f127021b00da6f07dd9424f45937422961/doc/model/architecture.md)
