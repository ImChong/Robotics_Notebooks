---
type: entity
project_id: lightnav-0-5
project: https://www.lightorigins.com/en/blog/lightnav-0.5
code: https://github.com/lightorigins/LightNav-0.5
status: complete
updated: 2026-12-24
tags: [navigation, vla, real2sim, sim2real, light-origins]
summary: "LightNav-0.5 用程序化场景扩展导航后训练环境，沿用相机闭环输出本体坐标系航点的部署接口。"
original:
  - ../../sources/blogs/lightorigins_lightnav_0_5_2026-12-03.md
sources:
  - ../../sources/papers/confluxnav_arxiv_2612_34907.md
  - ../../sources/blogs/lightorigins_lightnav_0_5_2026-12-03.md
  - ../../sources/repos/lightnav-0-5.md
  - ../../sources/models/lightnav-0-5.md
related:
  - ./paper-confluxnav.md
  - ./lightnav-0-5-flash.md
  - ./paper-lightnav-0.md
  - ./light-origins.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/zero-shot-object-navigation.md
  - ../methods/robot-navigation-workflow.md
---

# LightNav-0.5：用程序生成仿真，扩展开放环境导航 | LightNav-0.5: Scaling Real2Sim2Real with Code as World, Toward General Navigation in the Wild

[官方技术发布](https://www.lightorigins.com/en/blog/lightnav-0.5) · [代码](https://github.com/lightorigins/LightNav-0.5) · [模型权重](https://huggingface.co/LightOriginsHQ/LightNav-0.5) · [后训练技术报告 ConfluxNav](https://arxiv.org/abs/2612.34907)

## 一句话定义

LightNav-0.5 用带几何与碰撞规则的程序化场景扩大后训练覆盖面，再以相机观测和语言任务为输入，闭环预测机器人局部航点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN | Vision-and-Language Navigation | 按图像和语言指令导航 |
| SFT | Supervised Fine-Tuning | 根据仿真规划生成的示范后训练 |
| RL | Reinforcement Learning | 从策略与仿真环境的在线交互中学习 |
| RVQ | Residual Vector Quantization | 把轨迹编码为分级动作 token |
| SPL | Success weighted by Path Length | 同时衡量成功与路径效率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 亮源新创（Light Origins） |
| 原始资料 | [官方技术发布](https://www.lightorigins.com/en/blog/lightnav-0.5)，2026-12-03 |
| 前代 | [LightNav-0](./paper-lightnav-0.md)；arXiv:2608.30935 只标识前代 |
| 产物 | [官方代码与许可](../../sources/repos/lightnav-0-5.md) · [权重和 RVQ 码本](../../sources/models/lightnav-0-5.md) |

## 为什么重要

加倍同一场景中的回合，与增加新的空间布局和干扰条件，不是同一种数据扩展。官方报告训练环境从 2,000+ 增至逾 10,000，后训练数据约从 4,000+ 小时增到 20,000 小时。[视觉语言导航](../tasks/vision-language-navigation.md)在这里从固定扫描库扩展到可生成道路、建筑和物体布局的环境，仍可与扫描重建合用。

## 核心原理与流程

1. Light World Engine 采样资产、布局、光照和天气参数，并定义动态交通参与者及碰撞规则；照片/视频用于校准场景分布，训练与评估仍使用部分扫描重建。
2. 用已知几何合成路径与对应语言、图像、动作供监督微调。在线强化学习改由策略产生动作，以相同仿真规则评分；开发者称评测环境及物体留出。
3. 部署时传送相机帧及当前指令，模型返回机器人坐标系航点和停止标记。文本引导的长程演示仍依赖第三方地图供应转向指令，高层路线不由模型端到端产生。

```mermaid
flowchart LR
    A["现实参照与扫描场景"] --> E["参数化仿真：布局、资产与条件"]
    E --> D["几何规划生成对齐示范"]
    D --> S["监督微调"]
    E --> R["可交互仿真环境及评分"]
    S --> R
    R --> M["在线强化学习后的导航模型"]
    M --> V["留出场景与任务评估"]
    M --> W["相机与语言输入，解码局部航点"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as lightnav-ws-client
    participant W as Connection
    participant A as NavAgent
    participant N as NavService
    C->>W: login 后 reset，固定相机与本体
    C->>W: next，发送帧和指令
    W->>A: observe，追加图像历史
    alt 指令非空
        W->>N: predict agent
        N-->>W: 预测轨迹及停止状态
        W-->>C: 回传航点、时间步与停止字段
    else 仅预热历史
        W-->>C: 确认收帧，不推理
    end
```

这是固定提交的服务路径，客户端本体控制不由 WebSocket 服务代办。完整 GPU/真机闭环未运行。

## 后训练技术报告：ConfluxNav

[ConfluxNav 作者项目页](https://luoac.github.io/ConfluxNav-web/)明确写明是 LightNav-0.5 的后训练技术报告，代码指向本仓库。其方法为单独训练 VLN、ObjectNav、EVT 三类 RL 专家，再利用学生自行访问的状态进行 MOPD；参见[独立论文节点](./paper-confluxnav.md)。论文 4B 全景三项代表任务均值 75.8%，三专家 76.0%，联合 RL 74.2%。博客与论文某些结果存在口径差异，例如全景 DT 82.8%（模型卡）与 82.1%（论文表 V）；保留各自报告数字，不强行视为同一运行。论文 0.8B 实验不可直接认定为 Flash 权重。

## 工程实践

- 先按[机器人导航工程流程](../methods/robot-navigation-workflow.md)确认停机、控制仲裁、坐标系和控制周期，再换相机。公开配置中 `vlnce` 与 `trackvla` 都为 10 FPS、10 步输出；实际部署要另测采集到执行的延迟。
- [零样本目标导航](../tasks/zero-shot-object-navigation.md)对比应固定传感器组合。全景、单针孔与多相机绕体输入拥有不同的视野和预处理。
- 主模型 BF16 权重单文件约 9.10 GB（8.47 GiB），4,549,853,696 参数；实际运行还需要额外内存，8 GiB GPU 不能直接据此承诺运行。权重和推理源码已发布；2026-12-22 [Flash 端侧版](./lightnav-0-5-flash.md) 已有官方发布及演示，未查到 Flash 独立公开代码与权重。许可为自定义 Light License；任一商业阈值（关联方合计超过 50 台物理设备或累计 10 万美元收入）前须获得另行书面商业许可，内部非商业研究等有条件豁免；分发须保留版权及许可，大规模产品另有署名条件。集成前核对原文，不使用前代 Apache-2.0 许可推定。

## 评测与结论

| 作者报告 | 结果 | 口径 |
|---|---|---|
| R2R / RxR 成功率 | 79.5% / 85.3% | 全景；单针孔 76.0% / 82.2% |
| MP3D ObjectNav / HM3D-OVON Unseen | 65.8% / 58.0% | 全景；单针孔 62.2% / 53.8% |
| LightWorld-Bench | 22.9% → 72.6% | 自建九类任务均值，0 对 0.5 |
| INSIGHT-Bench v2 | 58.4% → 69.6% | 在修订后指令集上对比，不能把 v1 成绩混进来 |
| SFT 环境规模消融 | R2R 68.5% → 72.8%；LightWorld 55.1% → 61.0% | 半量到全量；无 RL，不是最终模型结果 |

**复现的关键**是把传感器视野、训练场景变化和部署控制栈分开验收，不能只对照榜单上的一个成功率。

## 局限与风险

- 真实机器人材料以演示为主，不代表公开道路或人群环境的统计安全性；户外长程路线使用第三方地图的文字指引。
- 自建 LightWorld-Bench、INSIGHT-Bench v2 与训练场景生成器未在本次仓库核验中确认可独立复现。公开仿真可操作示例不等同完整发布。
- 航空 28.6% 是固定高度的零样本协议；61.9% 使用扩展动作空间并补充航空数据。它们不是同一设置，更不是实飞成功率。

## 关联页面

- [LightNav-0.5 Flash](./lightnav-0-5-flash.md) — 蒸馏后的 0.8B 端侧版本，与此 4B 版分开验收。
- [LightNav-0](./paper-lightnav-0.md) · [Light Origins](./light-origins.md) · [导航纵深路线](../../roadmap/depth-navigation.md)

## 参考来源

- [ConfluxNav 后训练技术报告](../../sources/papers/confluxnav_arxiv_2612_34907.md)

- [官方技术发布全文归档](../../sources/blogs/lightorigins_lightnav_0_5_2026-12-03.md)
- [固定源码](../../sources/repos/lightnav-0-5.md) · [固定模型](../../sources/models/lightnav-0-5.md)

## 推荐继续阅读

- [官方图 2、5、6、9](https://www.lightorigins.com/en/blog/lightnav-0.5)：先对比 SFT 与 RL 规模曲线，再对照单针孔与全景的最终指标。
