---

type: entity
tags: [world-models, spatial-intelligence, generative-ai, 3dgs, 3d-reconstruction, real-to-sim, diffusion, transformer]
status: complete
arxiv: "2612.12474"
updated: 2026-12-10
original:
  - ../../sources/papers/worldlabs-atlas-arxiv-2612-12474.md
  - ../../sources/blogs/worldlabs_atlas_omni_world_model.md
  - ../../sources/sites/worldlabs-atlas-viewfinder.md
  - ../../sources/repos/worldlabs-atlas-skills.md
related:
  - ./world-labs.md
  - ./marble-world-model.md
  - ./mundo-world-model.md
  - ./spark-3dgs-renderer.md
  - ../methods/generative-world-models.md
  - ../concepts/video-as-simulation.md
  - ./gs-playground.md
  - ./paper-phi-wm-acteffect.md
  - ./paper-lpwm.md
sources:
  - ../../sources/papers/worldlabs-atlas-arxiv-2612-12474.md
  - ../../sources/sites/worldlabs-atlas-viewfinder.md
  - ../../sources/repos/worldlabs-atlas-skills.md
  - ../../sources/blogs/worldlabs_atlas_omni_world_model.md
  - ../../sources/sites/worldlabs-ai.md
  - ../../sources/blogs/wechat_tencent_world_model_questions_2026-09-05.md
summary: "Atlas 是 World Labs 2026 年发布的 omni 世界模型：多模态自回归扩散 Transformer，以 3D spatial context 统一相机可控生成、稀疏视角重建、时空仿真与文生图；将驱动 Marble 等产品，提供 Viewfinder 与云端 API，未公开权重。"
---

# Atlas：从重建到生成的自回归视图合成 | Atlas: Autoregressive View Synthesis from Reconstruction to Generation

**Atlas** 是 [World Labs](./world-labs.md) 在 2026-09 公开的 **下一代世界模型**：从零预训练、原生融合 **文本、图像、视频与 3D**，用 **共享 spatial context**（每张观测锚定在 3D 位姿）条件生成后续多模态输出。架构上为 **多模态自回归扩散 Transformer**（rectified flow + Transformer），官方将其定位为可 **生成、重建与仿真** 任意世界的 **omni** 基座，并明确指向 **机器人 Real-to-Sim**（导航与操作）与创意管线中的 **相机可控长视频**、**稀疏视角 3D 重建**。

## 一句话定义

以 **3D grounded spatial context** 为核心的 **omni 世界模型**，在同一套自回归扩散 Transformer 里统一 **新视角合成、显式 3D 输出、时空 reframing 与机器人传感器仿真**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB | Red Green Blue | 三通道彩色图像，机器人视觉与生成模型常用观测 |
| 3DGS | 3D Gaussian Splatting | 用各向异性高斯点云表示场景并可实时光栅化渲染的 3D 表征 |
| Real-to-Sim | Real to Simulation | 从真实采集数据构建可交互仿真环境的工作流 |
| RICE | Rigid Invariant Camera Encoding | 让注意力读取图块间相对相机变换 |
| NVS | Novel View Synthesis | 从已知观察合成指定相机的新视图 |

## 为什么重要

- **「世界模型」的 3D omni 样本**：与仓库内大量 **像素视频 rollout** 或 **状态动力学 RWM** 不同，Atlas 把 **相机几何、深度图与 splat 点云** 放进同一序列生成框架，是观察 **空间智能 + 生成式重建/仿真合一** 的产业参照。腾讯科技 2026-09-05 访谈把它与 [LpWM](./paper-lpwm.md) / [ActEffect](./paper-phi-wm-acteffect.md) 并列，说明同一词下产品、稀疏 JEPA 与训练反馈器并不互替。
- **机器人 Real-to-Sim 叙事**：博客展示用手机短视频重建大场景，再沿规划路径生成 **机载 RGB+depth**；与 [Video-as-Simulation](../concepts/video-as-simulation.md) 共享「用生成模型补观测」动机，但强调 **显式 3D 与传感器一致 rollout**。
- **与 Marble / Spark 产品链闭合**：重建输出为 **3D Gaussian splats**，与 [Spark](./spark-3dgs-renderer.md) 渲染栈及 Marble 资产格式对齐；Atlas 定位为 **未来 Marble 等产品的模型底座**。

## 流程总览

```mermaid
flowchart TB
  subgraph inputs [多模态输入]
    T[文本]
    I[图像 / 视频帧]
    P["相机位姿与时间戳"]
    D["深度或尺度锚（可选）"]
  end
  SC["共享上下文：RICE 相机与时间条件"]
  AR["逐视图自回归序列"]
  DF["潜空间流匹配去噪"]
  A3["Atlas-3D 深度后训练头"]
  subgraph outputs [多模态输出]
    V[新视角图像 / 长视频]
    PC[点云]
    GS[3D Gaussian Splats]
    SIM[机器人 RGB + Depth rollout]
  end
  T --> SC
  I --> SC
  P --> SC
  D --> SC
  SC --> AR --> DF
  DF --> V
  V -->|"生成视图可回填上下文"| SC
  DF --> A3
  A3 --> PC
  A3 --> GS
  V --> SIM
  A3 --> SIM
```

## 核心能力（归纳）

| 能力 | 机制要点 | 机器人 / 仿真读法 |
|------|----------|-------------------|
| **相机可控生成** | **原生相机几何** 输入（优于纯文本运镜描述）；1–6 参考图；最长约 **1 min @ 1440p** | 可用作 **虚拟多机位 / 轨迹可控** 的场景扩展与数据增广 |
| **空间重建** | 1–百余视角；少视角 **想象**、多视角 **忠实**；输出 2D、点云、splat | **Real-to-Sim 几何底座**；与专用重建模型对比博客称 SOTA 级误差 |
| **时空仿真** | 多机位视频 → **子弹时间 reframing**；同一模型生成机器人所见 RGB+depth | **导航 / 操作** 的传感器一致 rollout；可改物体、光照、背景做变体 |
| **图像生成** | 文生图、360 全景（非主任务） | 与创意管线相邻，非控制回路主路径 |

**Spatial context 编辑**：可将多张无关参考图放入 3D 空间并插值生成过渡场景（门廊、走廊等），体现 **世界知识 + 几何缝合** 而非单图外推。

## 模型架构：技术报告

[报告 v1](https://arxiv.org/abs/2612.12474v1) 将重建与生成看成同一个视图预测问题：目标视角与已知画面的**共视区域**越大，输出越受证据约束；未见部分则可能随采样或文字变化。训练使用 14B 主模型（消融 5B），在 FLUX.2 图像 VAE 潜空间进行逐帧扩散；每个新的视图可读取之前的真实或生成视图。逐帧自回归并不要求按视频时间顺序生成，离线可以先铺较疏的锚点，再补中间帧。

- **相机、时间、尺度各自处理。** RICE 用图块中心射线定义局部坐标系，使注意力依赖图块间的相对变换，不绑定场景的全局坐标原点；时间戳由 RoPE 编码。单图可以传入可选深度锚以约束尺度。报告模型接收相机位姿，不自行预测位姿。
- **Atlas-3D 是深度后训练版本。** 从新视角模型继续训练，输入/输出仍可混用带位姿 RGB 与深度；轻量密集头单步回归对数深度，反投影后由高斯分支预测每像素 splat 参数。生成视角补密有助高斯重建，但补密结果并不增加真实观测证据。
- **长序列有取舍。** 分层 rollout 与少步蒸馏可节省推理成本或减轻漂移，但不能保证长期不漂移。论文提示高帧率输出会闪烁。

## 评测与对比

| 评测 | 报告结果 | 口径 |
|---|---|---|
| Orbia 相机可控生成（表 1） | Atlas 总分 85.8、相机控制 93.3；WorldCrafter-Fast 为 80.9、85.8 | 单图、文本和指定相机轨迹；Atlas 使用 MoGe-2 估算的深度设置场景尺度，不是裸图估计真值深度 |
| Atlas-3D 多视图深度（表 2、附录 G） | 七数据集平均 AbsRel ×10⁻³：已知位姿 25.5，使用 VGGT-Ω 估计位姿 33.8 | 深度按场景对齐尺度后评估；估计位姿组与 π⁴ 的差异落在统计误差内 |
| 高斯重建（表 3） | 6 个数据集、744 例；2× 视图补密将平均 LPIPS 从 0.293 降到 0.284；直接生成目标视图为 0.188 | 对留出视图评分，不代表网格碰撞精度 |
| 动态场景（表 4） | Cam×Time / NVDynScene 的 LPIPS 为 0.189 / 0.236；低共视 DyCheck / AnyViewBench 的 MIND 为 16.2 / 36.4 | 高共视用重建误差；低共视看分布，不能把两类数值互比 |

## 工程实践

| 项目 | 状态（截至 2026-12-09） |
|------|-------------------------|
| **公开 API / 权重** | Web 应用和云端 API 已有公开入口；需登录或配置项目凭证。作者计划 2027 年初发布模型代码和权重，目前未见下载入口 |
| **输出格式** | 2D 帧/视频；**点云**；**3D Gaussian splats**（与 Marble 一致） |
| **重建输入** | 普通手机视频即可（博客示例 24 帧重建大场景）；多机位 reframing 约 3–5 相机 |
| **评测** | 相机跟随：第三方人工偏好；重建：多 benchmark 对专用开源模型 **更低误差**（见博客图表） |
| **Scaling** | 官方称随预训练算力提升持续改进 |

### Viewfinder：单图空间外扩到可浏览资产

[Viewfinder](https://atlas.worldlabs.ai/workflows/viewfinder/new) 是 Atlas 的交互工作流，不是新论文或独立模型。先估计照片的相机与深度，在可见空地里摆放新相机；Atlas 沿新相机生成图像和深度，操作者可以剔除视图间不一致的结果，再扩展下一轮。最后可以渲染相机路径，也可以把保留的带位姿 RGBD 帧重建成 SPZ。官方 [陶艺工作室例子](../../sources/repos/worldlabs-atlas-skills.md) 用原图加九个生成视角输出 200 万个 splat，拟合约 18 分钟；不是截图实例的测速。

```mermaid
flowchart LR
    img["原始照片"] --> pose["估计相机与深度"]
    pose --> novel["选目标相机，生成新视角 RGBD"]
    novel --> check["检查视图重叠、深度和冲突"]
    check -->|"补覆盖面"| novel
    check --> video["相机路径渲染"]
    check --> splat["拟合 SPZ 高斯场景"]
    splat --> view["浏览器渲染外观"]
    splat --> mesh["可选网格和碰撞代理"]
```

**渲染与碰撞分开验收。** 3DGS 表示外观，并不自带碰撞；Atlas 网格任务从可见表面提取网格，也可另输出拟合碰撞盒 GLB。先用源图、补拍图或量测检查坐标尺度、地面连续性、窄口净空和碰撞代理边界，再考虑导入仿真。挡住相机的门后区域是推断，不是已扫描或可安全通行的空间。浏览器渲染已导出场景和 Frameboy 云端生成实时预览也不是同一条链路。

## 源码运行时序图

（注：World Labs 官方未开源 Atlas 模型训练/推理源码与权重，本节对齐公开客户端工作流与 Viewfinder/CLI 交互。）

对应官方 `atlas-splats` 的 CLI 调用与请求 JSON；不推测 Viewfinder 私有实现。下图未在本次实际发起生成或下载。

```mermaid
sequenceDiagram
    participant User as 编辑者
    participant CLI as World Labs CLI
    participant API as Atlas API
    participant Render as 浏览器或 Blender
    User->>CLI: 提供一张参考图
    CLI->>API: 上传后提交 images2PosedRGBD
    API-->>CLI: 带位姿的 RGBD 资产
    loop 分轮增加视角
        CLI->>API: atlasGenerate 加目标相机与现有帧
        API-->>CLI: 新视图与深度
        User->>CLI: 保留一致的帧
    end
    CLI->>API: 提交 posedImages2Splats
    API-->>CLI: 返回 operation ID
    CLI->>API: 等待成功并下载产物
    API-->>CLI: SPZ
    CLI-->>Render: 加载导出的场景资产
```

## 局限与风险

- **开放边界**：官方客户端工作流、示例请求和 Spark 渲染器可查；未见 Atlas 模型权重、训练实现或 Viewfinder 应用源码。报告页「Code」未链接模型仓库；上文时序图描述的是公开客户端，不是模型内部运行时序。
- **想象 vs 忠实**：少视角时模型用世界知识 **补全不可见区域**，不适合需要 **毫米级测绘** 的工业场景而不加足够观测。
- **物理与接触**：生成式 RGB/depth/splat **不保证** 可执行动力学、接触约束或可证明安全；机器人训练仍须与解析仿真或真机闭环校验。
- **与 Boston Dynamics Atlas 机器人无关**：本页指 World Labs **世界模型** 产品名，勿与 [人形硬件选型](../queries/humanoid-hardware-selection.md) 中的 Atlas 平台混淆。

## 结论

用已知和生成视图作为同一序列的上下文，使一个模型覆盖新视角重建与有条件的场景生成；应用时仍须按证据来源验收。

- 对测量或机器人用途，留出真实机位检查重投影和深度；不要把少视角补全当作测量。
- 需要可复用资产则选 Atlas-3D 的输出，同时把外观渲染、尺度、碰撞几何分开检查。
- 测长序列时依次记录漂移、帧间闪烁和回到输入视角时的一致性，而不是只看起始画面。
- 公共 API 调用与开放模型复现分别记录；计划发布日期不是下载许可。

## 关联页面

- [统一多模态 Token（Unified Multimodal Tokens）](../methods/unified-multimodal-tokens.md) — 相机条件、重建与生成共享多模态接口，统一主干不意味着所有输出采用同一 tokenizer 或解码器。

- [Mundo（显式代理与物理仿真驱动的定制世界模型）](./mundo-world-model.md)

- [World Labs（空间智能与世界生成）](./world-labs.md)
- [Marble（当前可注册的多模态世界产品）](./marble-world-model.md)
- [Spark（Web 3DGS 渲染器）](./spark-3dgs-renderer.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [Video-as-Simulation](../concepts/video-as-simulation.md)
- [GS-Playground（3DGS × 并行仿真）](./gs-playground.md)

## 参考来源

- [Atlas 技术报告全文归档](../../sources/papers/worldlabs-atlas-arxiv-2612-12474.md)

- [Atlas Viewfinder 与 API 文档归档](../../sources/sites/worldlabs-atlas-viewfinder.md)
- [官方客户端示例归档](../../sources/repos/worldlabs-atlas-skills.md)

- [Atlas 技术博客归档](../../sources/blogs/worldlabs_atlas_omni_world_model.md)
- [World Labs 官方站点归档](../../sources/sites/worldlabs-ai.md)

## 推荐继续阅读

- [World Labs 公开技术报告与示例](https://worldlabs.ai/blog/atlas-paper)

- [Atlas: A World Model for Spatial Intelligence（官方博客）](https://www.worldlabs.ai/blog/atlas)
- [World Labs 首页](https://www.worldlabs.ai/)
- [Streaming 3DGS worlds on the web（Spark 2.0）](https://www.worldlabs.ai/blog/spark-2.0)
