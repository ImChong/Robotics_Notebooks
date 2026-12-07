---
type: entity
project_id: realmobility-117k
arxiv: "2611.41540"
venue: "arXiv"
code: https://github.com/yypxyypx/RealMobility-117K
tags: [paper, dataset, real2sim, articulated-assets, hku, hkust, hkust-gz, sysu, tsinghua, d-robotics, horizon-robotics, shenzhen-loop-area, transcengram]
status: complete
updated: 2026-12-07
summary: "从生成视频的多状态运动恢复关节，再重建纹理几何，发布 117,130 个带结构和估计物性的可交互资产。"
original:
  - ../../sources/papers/realmobility-117k-arxiv-2611-41540.md
sources:
  - ../../sources/papers/realmobility-117k-arxiv-2611-41540.md
  - ../../sources/datasets/realmobility-117k.md
  - ../../sources/repos/realmobility-117k.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-simulation-integration.md
  - ../../roadmap/depth-real2sim.md
---

# RealMobility-117K：用视频运动与三维生成对齐构建关节化资产（A Realistic Articulated Object Dataset via Aligning Video Motion with 3D Generation）

## 一句话定义

先用生成的视频表示部件怎么动，再用跨状态三维对齐提取关节结构，最后生成可导出的纹理网格和物理属性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 从部件渲染图估计语义、尺寸和物性 |
| gIoU | Generalized Intersection over Union | ACD-135 上比较匹配部件的几何重叠 |
| GLB | Binary glTF | 同时提供可渲染部件与凸碰撞几何 |
| MJCF | MuJoCo XML Configuration Format | 仿真导出的模型格式之一 |
| URDF | Unified Robot Description Format | 表达链接、关节与碰撞体的模型格式 |

## 为什么重要

生成一张好看的柜子不等于生成门能开、抽屉能拉的仿真资产。RealMobility 把视觉生成、运动结构和物性标注分开，让使用者能分别验收，而不是用一个视觉分数代替交互可用性。

| 维度 | 核对信息 |
|---|---|
| 机构 | 深圳河套研究院（Shenzhen Loop Area Institute）、香港大学、地瓜机器人、地平线、TranscEngram、香港科技大学、中山大学、清华大学、香港科技大学（广州） |
| 规模 | 117,130 件资产、89 类；72,290 个转动关节、125,007 个移动关节及 19,211 个可分离部件 |
| 模态 | 分部件纹理 GLB、凸碰撞几何、关节与估计物性 JSON、打开状态预览图 |
| 许可证 | 公开下载；固定 HF 版本未标明许可证，商用及再分发权利未核实 |
| 重定向就绪度 | 不是人体动作集；提供资产关节与几何，仍须验收物体碰撞、关节轴、限位和驱动力 |

## 核心原理与方法

模型根据静态参考图生成包含部件运动的短视频。各关键状态经像素对齐的 3D 生成器重建成稀疏体素，经 UV 对齐到固定主体后，用跨状态投票分割可动部分，再从对应运动拟合旋转轴或平移方向。随后补全抽屉内腔等不可见结构，解码网格和纹理。大规模资产版本再经过人工验收、物性估计和凸碰撞分解。这里的“无需训练”指该资产生成流程不额外训练专用模型，并不意味着不依赖预训练生成器。

```mermaid
flowchart LR
  A["参考图与关节语义"] --> B["生成运动视频与选择关键帧"]
  B --> C["各状态像素对齐的稀疏体素重建"]
  C --> D["跨状态对齐与部件投票"]
  D --> E["拟合关节轴与补全内部几何"]
  E --> F["纹理网格与人工验收"]
  F --> G["估计物性、生成凸碰撞与资产文件"]
```

## 源码运行时序图

不适用：官方发布仓固定提交仅有 README（Code is coming soon）。数据卡虽提到导出脚本，当前未能在作者公开仓定位实现；不把论文中的转换流程写成已核验的源码调用链。

## 评测与对比

- 结构恢复在 ACD-135 上与同类单图方法对比；视觉用户研究另评输入一致性和纹理，不等价于物理准确性。
- 作者用同一 Particulate 配置比较训练资产。在与 Articraft 等量的 9,854 件条件下，RealMobility 的静止态 gIoU 为 0.452，Articraft 为 0.171；2,087 件的 PartNet-Mobility 为 0.295。该结果来自公开论文表 4，并非本库重训。
- Franka 在 MuJoCo 拉抽屉、在 SAPIEN 开衣柜门、在 Genesis 提壶盖是不同的仿真示范；没有由此推导三平台性能排序或真机成功率。

## 工程实践与局限

先按场景筛选类别，再取一个分片做尺度、坐标、关节限位和碰撞体检查。使用估计的质量、摩擦前按实际对象或目标工位校准，再测可达性、所需力和接触稳定性。人工检查外观与可动结构，不等于逐件物性实测；本次查阅数据卡与源码发布边界，未运行仿真或复算训练结果。

## 结论

该数据的优势是大规模提供带部件和关节结构的纹理资产；不宜把默认物性直接当作实物标定。

- 做接触实验前分别验证渲染、碰撞与真实触发力。
- 复现表 4 应使用官方 9,854 资产列表和相同评估协议。
- 再分发或商用前先核实发布方授权范围。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)：单件关节资产进入场景前的几何与行为验收。
- [仿真系统集成](../methods/robot-simulation-integration.md)：资产导出之后的仿真加载、检查和闭环。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：Stage 2 区分关节补全与物性标定。

## 参考来源

- [论文与附录核对记录](../../sources/papers/realmobility-117k-arxiv-2611-41540.md)
- [数据卡与版本](../../sources/datasets/realmobility-117k.md)
- [发布仓核对](../../sources/repos/realmobility-117k.md)

## 推荐继续阅读

读[原论文第 6 节](https://arxiv.org/html/2611.41540v1#S6)并对照[官方数据卡](https://huggingface.co/datasets/yypx123/RealMobility-117K)，先选择抽屉或门这一类单关节样本做导入验收。
