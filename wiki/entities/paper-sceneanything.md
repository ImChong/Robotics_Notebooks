---
type: entity
project_id: sceneanything
arxiv: "2611.25340"
project: https://research.nvidia.com/labs/rtr/project/sceneanything/
tags: [paper, nvidia, 3d-reconstruction, real2sim, blender, agent-harness, simulation, verification]
status: complete
updated: 2027-01-02
summary: "用共享的几何观测、参数化 Blender 生成器、可见性与拟合分级、独立盲评和物理审计从视频重建可编辑场景；视觉与物理验收分离。"
original:
  - ../../sources/papers/sceneanything-arxiv-2611-25340.md
sources:
  - ../../sources/papers/sceneanything-arxiv-2611-25340.md
  - ../../sources/sites/sceneanything-project.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-agent-harness.md
  - ./paper-lyra-2.md
  - ./paper-actmirror.md
  - ./robosimstudio.md
  - ./paper-momainf.md
---

# SceneAnything｜从视频重建可编辑三维网格世界

[论文](https://arxiv.org/abs/2611.25340) · [官方项目](https://research.nvidia.com/labs/rtr/project/sceneanything/) · [100场景下载与案例](https://research.nvidia.com/labs/rtr/project/sceneanything/all_results/) · [补充材料](https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf)

## 一句话定义

NVIDIA、曼彻斯特大学与UC San Diego提出的多智能体重建框架，让专用几何工具负责测量、编程智能体按共享观测生成可单独编辑的网格、独立评判器负责接受修订。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| SfM | Structure from Motion | 从多视角估计相机与三维结构 |
| LOD | Level of Detail | 细节层次，按可观测性与拟合选择 |
| IoU | Intersection over Union | 掩码交并比 |
| PBR | Physically Based Rendering | 基于物理的渲染材质 |
| LPIPS | Learned Perceptual Image Patch Similarity | 图像感知差异，越低越像 |
| BA | Bundle Adjustment | 联合优化相机及结构 |

## 为什么重要

外观相似的单一3DGS并不说明家具、门窗和机械部件可编辑；自动分工重建的目标是可拆分、可修改、可检查的场景资产。对Real2Sim而言，需要继续校验碰撞与物性、重置及机器人任务契约。

## 核心原理

- **共享测量而不是猜尺寸：** 从连续视频提取Lyra2相机与深度，工具诊断视差、重投影、垂直和尺度；两独立尺度参照，必要时COLMAP/GLOMAP重解或旋转BA。Mask2Former、SAM3.1、SAM2.1依次提供语义、实例、时序身份。3D点投票、射线与测量平面相交、正射视图用于几何定位。估计量并非真值。
- **组件合同：** owner定义组件/家族/实例及支撑，作者生成可参数调节的Blender脚本；分别记录观测、估计、遮挡推断；同一材质和相机下渲染，不能直接投影原视频纹理。允许复用已验收生成器与经验条目，不额外训练模型。
- **可视性与拟合LOD：** L0程序化区域统计；L1个体位置、尺度、姿态按自身掩码拟合；L2细到独立部件。初始S1至少2帧、占比中位≥0.1%；S2至少3帧≥1%、部件中位宽≥15px等按族记录。L2部件拟合后整物可见轮廓中位IoU≥0.6，否则降级；近距离新视角追加推断细节，不能标记为观测。隔离几何失败而非强行全精度。
- **独立验收：** 候选相对父版本先检查支撑/穿透、非灯具发光、反照率，动态掩码中位IoU不可降>0.005；同相机、曝光、场景和时间戳盲评，两次换位方向一致才计入。双侧符号检验 p<0.05、主组胜、其他组不败、相同图控制平局才接受。事先声明的必要物理有效性纠错采用不败例外。提前停至少8对、剩余全判同判定概率>0.95，控制异常则全判。
- **可复用资产：** accepted scene 更新父版本；接受生成器记来源、证据及单独查看记录；经验库保存适用/失败条件。

## 流程总览

```mermaid
flowchart TD
  V["单段视频与时间戳"] --> G["Lyra2 相机深度先验"]
  G --> Q["相机与公制尺度诊断"]
  Q --> M["语义实例与多帧追踪"]
  M --> O["共享几何观测及证据"]
  O --> P["Owner 组件计划"]
  P --> A["Authors 参数化 Blender 程序"]
  A --> L["按可见性与拟合选择 LOD"]
  L --> S["组装及光照运动拟合"]
  S --> T["候选物理审计"]
  T --> J["独立换位盲评"]
  J --> R["接受规则与父场景"]
  R --> P
  R --> LIB["可复用生成器与经验库"]
  R --> B["可编辑语义网格场景"]
```

## 盲评验收与迭代

```mermaid
sequenceDiagram
  participant O as Owner
  participant A as Author
  participant H as Harness
  participant J as Independent Judge
  O->>A: 指定缺陷与共享测量
  A->>H: 参数化候选及证据
  H->>H: 同父版本运行物理和运动审计
  alt 审计通过
    H->>J: 相同相机渲染与参考，隐藏身份
    H->>J: 左右交换及相同图控制
    J-->>H: 一致胜败或平局
    H->>H: 双侧符号检验与组间门槛
    H-->>O: 接受新父版本或保持旧版本
  else 审计失败
    H-->>O: 拒绝候选，保留父场景
  end
```

图依据论文算法1/§3与补充S2。官方harness运行源码未发布，非真实API调用时序。

## 实验与对比

| 结果 | 作者数字 | 边界 |
|---|---|---|
| 直接智能体比较 | Opus5.5 LPIPS0.66 / Astra0.69 / SceneAnything0.51 | 30场景、101已见帧；DINOv3 0.55/0.52/0.76 |
| 几何基线 | LPIPS0.50 vs0.56/0.61/0.67；新视角DINO0.53 vs最高0.38 | 21运行中共同配准10，内容相似非几何精度 |
| LOD消融 | 三花坛0.64→0.55、0.65→0.57、0.70→0.58；城市0.53→0.49 | 受规则影响的像素 |
| 开权重author | DeepSeek0.55，Nemotron0.58，Opus0.47 LPIPS | 11共同场景、固定Opus owner/judge；19h六场景单模型全角色1/6或4/6，混合各6/6 |
| 回放提前停 | 183组中99.1–99.6%判定一致，66–91% sheets | 与全量同评判协议比较，不是场景几何正确率 |
| 成本 | 中位$47，范围$18–111 | 40 Commons视频，输出token费；非端到端费用，不含视觉模型/拟合/渲染 |

## 结论

将观测测量、程序构造和独立验证分开，保留候选的证据、推断和失败诊断，可以降低单一生成者自评误差。LPIPS的相对降幅约22.7%（0.66→0.51）是原相机感知差异，不代表场景物理精确度同幅提升。

## 工程实践

- 官方教堂425帧案例右侧中殿21排、间距0.69m、拟合IoU0.91；全部六区109+角间6=115张，遮挡东区16排为推断。首轮44帧整体座椅IoU0.77；最终10次接受修订。工程上可迁移“测量坐标与规则共享、同父盲评”的组织方式。
- 已实际下载官方 Ladakhi kitchen 7.62 MB 文件，用Blender 4.3.2后台禁自动执行只读；427/427 mesh带语义标签，4灯、190材质；无mesh rigid_body、无constraint、活动场景camera为空，旧版读取有警告。不是直接simulation-ready或已复现生成器。
- 独立复算符号检验8:0 p=.0078125，7:1 p=.0703125；5:0也不达显著，不能将单次胜出当批准。默认 LOD 三分支与椅数复核通过。
- 作为Real2Sim导入资产时另行处理度量标定、碰撞代理、惯性摩擦、关节类型与限位、语义、任务重置及物理测试。官网楼梯仿真策略、积木拆解、健身器械等是应用示例，质量/摩擦假设、关节需人工加入；不可声称真机成功率。

## 局限与风险

100个官方 .blend 链接已公开，下载许可需核对；原论文全套harness/训练运行实现尚未发布。不可见区域是推断而非重建真值，连续单镜头不适用于任意剪辑；非刚性人体重建未在论文验证。官方另版滑雪者示例为早期延伸。作者实报、独立审计仅一资产和规则fixture，不代表复现整套实验。

## 关联页面

- [视觉3D重建](../methods/visual-3d-reconstruction.md)、[仿真场景生成](../methods/robot-simulation-scene-generation.md)、[机器人Agent Harness](../methods/robot-agent-harness.md)
- [Lyra 2](./paper-lyra-2.md)、[ActMirror](./paper-actmirror.md)、[RoboSimStudio](./robosimstudio.md)、[MoMaInf](./paper-momainf.md)

## 参考来源

- [论文及两版补充材料核读](../../sources/papers/sceneanything-arxiv-2611-25340.md)
- [官方项目、下载与Blender资产核查](../../sources/sites/sceneanything-project.md)

## 推荐继续阅读

- [官方教堂逐阶段案例与全部下载](https://research.nvidia.com/labs/rtr/project/sceneanything/all_results/)
- [补充S1–S13](https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf)
