---
type: entity
project_id: ebkernel-glam
arxiv: "2609.14561"
tags: [paper, navigation, jepa, world-models, ebkernel, tsinghua, northeastern-us, ucla, sjtu]
status: complete
updated: 2026-12-25
summary: "GLaM（Cog-WM Nav 1.0）在在线构建的全局时空记忆上联合预测未来地图 token 与航点隐变量，使用真实观测核实目标；同一 50% HM3D ObjectNav 仿真子集 SR 78.50→86.89%、SPL 47.70→48.35%。"
original:
  - ../../sources/papers/ebkernel_glam_arxiv_2609_14561.md
sources:
  - ../../sources/papers/ebkernel_glam_arxiv_2609_14561.md
  - ../../sources/sites/ebkernel-cog-wm-1-0.md
related:
  - ../tasks/zero-shot-object-navigation.md
  - ../tasks/vision-language-navigation.md
  - ../concepts/embodied-semantic-cognitive-map.md
  - ./ebkernel-cog-wm.md
---

# GLaM / Cog-WM Nav 1.0：全局时空记忆上的隐空间导航

## 一句话定义

GLaM 学习从过去地图 token、导航目标与当前位姿预测未来地图 token 和相对航点隐变量；GLaM NAV 是包括真实观测建图、检索、目标核实、规划控制在内的完整导航系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| JEPA | Joint-Embedding Predictive Architecture | 隐空间预测学习 |
| RGB-D | Red Green Blue and Depth | 彩色及深度输入 |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| SR | Success Rate | 导航成功率 |
| SPL | Success weighted by Path Length | 成功兼路径效率指标 |

## 为什么重要

如果椅子或植物刚才看到、现在被墙挡住，依赖瞬时图像的策略容易重复探索。将真正观测的语义特征及坐标组织为可检索记忆，用预测帮助决定何处探索，再以可达性和实测目标决定停止，可以把记忆和运动控制分离。

| 条目 | 内容 |
| --- | --- |
| 机构 | 清华大学（Tsinghua）、具脑磐石（EBKernel Technologies）、美国东北大学（Northeastern University）、加州大学洛杉矶分校（UCLA）、上海交通大学（SJTU） |
| 原文 | [arXiv 2609.14561v1](https://arxiv.org/abs/2609.14561v1) |
| 证据 | HM3D ObjectNav v0.2 50%子集；Astribot S1 定性真机 |
| 开源 | 未发现本项目公开代码及权重 |

## 核心原理

```mermaid
flowchart TD
 A["RGB-D 四视图 + 位姿"] --> B["冻结视觉特征、深度投影与稀疏融合"]
 B --> C["Landmark / Graph-Voxel 记忆"]
 C --> D["按目标检索"]
 D --> E{"已观测并核实目标？"}
 E -->|是| F["直接导航"]
 E -->|否| G["GLaM：历史地图 token + goal + pose"]
 G --> H["未来地图 token"]
 G --> I["航点 latent"]
 I --> J["冻结 decoder：平面位姿增量"]
 H --> K["规划专家与当前地图可达性"]
 J --> K
 F --> K
 K --> L["底层控制器执行"]
 L --> A
```

从四 RGB-D 视图提视觉特征，深度反投影并按 voxel 融合，将三维坐标转换到当前机器人坐标系，用3D RoPE 编码；用有效 mask 处理截断/补零。输入投影至2560维。先以 MSE 训练航点 encoder/decoder，输入 [clip(Δx/sx), clip(Δy/sy), sinΔθ, cosΔθ] 经两层 MLP 4→da→2560与 LayerNorm，之后冻结；预测时用同一 decoder 恢复归一化航点。

Qwen3.5-0.8B、投影、两个 query 和回归头用有效 token 归一化的双 masked-MSE 训练；未来地图目标来自冻结视觉编码器及确定地图构建，航点目标来自冻结 encoder；输入是历史地图、goal、pose 而非候选动作序列。训练专家回放 Habitat/HM3D v0.2 577 episode、145场景、55,392步，1fps约15.4h观测；切成12,101多时间尺度样本。

## 与 BSC-Nav 的仿真评测对比

仿真 50% HM3D ObjectNav 子集，BSC-Nav 是作者按同一协议复现，成功条件包括主动 STOP、目标1m内且可观测。SR 78.50→86.89%（+8.39pp），SPL 47.70→48.35%（+0.65pp）；不能与全量榜单直接比，也不能据此说共同成功 episode 更短。论文§5.4未发布消融。

## 工程实践与真机导航示例

真机为 Astribot S1 轮式双臂人形本体、Jetson AGX Orin、RGB-D、LiDAR、本体传感：无预建图在办公室寻找植物；之后询问植物旁有什么（黑色垃圾桶）、再返回记忆位置。定性演示没有跨本体对照或端到端Hz/时延、碰撞率或大规模真机SR。地图预测只提供候选，不写入事实；低层控制仍需真实定位、几何可达性与防碰撞。

## 源码运行时序图

**不适用**：未找到官方可运行训练、推理或部署代码。上图按论文 Fig.2 与§3–4 描述整理，非源码调用关系。

## 局限与风险

专家回放不覆盖所有失败恢复；确定性 latent 回归不能表示多种未见布局与校准不确定性。地图受视觉、深度、位姿误差影响，固定 token 预算会遗忘部分空间；漂移、动态变化与更大空间鲁棒性未证实。类脑灵感并非神经同构。

## 结论

- 将地标、空间索引与未来预测分层，先验证真实观察再执行停止。
- 训练航点编码器的重建能力、真实路径可行性和预测误差是三类不同指标。
- SR与SPL增益分开，留出配对路线长度、碰撞、误停及实际推理总时间。
- 真机只验证了一个本体的示例，不等于通用地图导航控制器。

## 关联页面

- [开放词汇目标导航](../tasks/zero-shot-object-navigation.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [具身语义认知地图](../concepts/embodied-semantic-cognitive-map.md)
- [Cog-WM 路线](ebkernel-cog-wm.md)
- [导航纵深路线](../../roadmap/depth-navigation.md)

## 推荐继续阅读

- [GLaM 原文](https://arxiv.org/pdf/2609.14561v1)
- [Cog-WM Nav 1.1 报告](https://www.ebkernel.com/research/cog-wm-nav-1.1/)

## 参考来源

- [GLaM 论文原文归档](../../sources/papers/ebkernel_glam_arxiv_2609_14561.md)
- [Cog-WM 1.0 技术报告](../../sources/sites/ebkernel-cog-wm-1-0.md)
