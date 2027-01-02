---
type: entity
project_id: dmap
arxiv: "2612.35478"
project: https://dmap.observer/
code: https://github.com/cvg/dmap
weights: https://huggingface.co/ETH-CVG/dmap
institutions: [eth, google, microsoft]
authors: [Xudong Jiang, Philipp Lindenberger, Paul-Edouard Sarlin, Silvano Galliani, Christoph Vogel, Sunghwan Hong, Marc Pollefeys]
tags: [paper, sfm, slam, bundle-adjustment, 3d-reconstruction, dense-matching, gpu, pytorch, triton]
status: complete
updated: 2027-01-02
summary: "DMap 复用冻结3D基础模型的多视角特征，循环adapter按视图复用、稠密匹配按边细化，以规则源像素射线和Schur消元加速GPU束调整；ETH3D HR AUC@1° 88.64%，代码开放但配套权重非商用。"
original:
  - ../../sources/papers/dmap_arxiv_2612_35478.md
  - ../../sources/repos/dmap.md
  - ../../sources/sites/dmap.md
sources:
  - ../../sources/papers/dmap_arxiv_2612_35478.md
  - ../../sources/repos/dmap.md
  - ../../sources/sites/dmap.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/gauss-newton.md
  - ./paper-loopmap.md
  - ./colmap.md
---

# DMap｜稠密匹配与快速束调整三维重建

[论文 ICLR 2027](https://arxiv.org/abs/2612.35478v1) · [项目与可视化](https://dmap.observer/) · [代码](https://github.com/cvg/dmap) · [匹配头权重](https://huggingface.co/ETH-CVG/dmap)

## 一句话定义

让3D基础模型提供稳定的全局初值与稠密多视角特征，再用结构规则的亚像素几何优化纠正相机参数和深度，不依赖网络直接回归出最终高精度结果。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| BA | Bundle Adjustment | 联合优化相机位姿、内参和场景几何 |
| SfM | Structure from Motion | 从无位姿图像恢复相机和三维结构 |
| LM | Levenberg–Marquardt | 有阻尼的非线性最小二乘方法 |
| AUC | Area Under Curve | 此文相对位姿误差-召回积分 |
| ATE | Absolute Trajectory Error | 对齐后轨迹平移误差 |
| PCK | Percentage of Correct Keypoints | 匹配落入像素误差阈值的比例 |

## 为什么重要

- 学习模型负责找到非凸目标的合理收敛域，数值工具负责局部可度量精度。两者分工避免反复增加大型主干计算来逼近亚像素位置。
- 以源像素为锚而不合并成不规则全局稀疏轨迹，一张源图的规律网格共享目标视图集合，大幅简化 GPU 的访存。
- 可用于机器人离线建图、相机标定、Real2Sim 几何提取，但没有展示在线硬实时定位或真实接触仿真。

## 流程总览

```mermaid
flowchart TD
  I["无位姿照片 / 视频"] --> F["冻结 3D backbone：相机、深度、特征"]
  F --> A["循环 Local / Cross-view adapter，按视图复用"]
  F --> G["初值与视图图：稀疏边选择"]
  A --> D["粗 stride-4 和细描述符场"]
  D --> M["每边全局最近邻、13×13 窗口与 soft-argmax"]
  G --> M
  M --> R["RoMa-Ω 卷积亚像素细化"]
  R --> B["源射线深度 + 相机参数 + 重投影 / 深度先验"]
  F --> B
  B --> S["LM：Schur 消元独立深度，求相机约化系统"]
  S --> O["相机位姿、内参、深度"]
  O --> H["论文额外固定相机稠密深度 + 不确定性标定与融合"]
  H --> P["稠密点云"]
```

依据 Fig.2 / §3、附录 A–C、K；最后的论文融合路径与普通 CLI 输出口径不同。

## 核心机制

1. **匹配复用。** 默认论文 VGGT-Ω 冻结主干；adapter 从探针选择的块初始化，局部/跨视图注意力交替、共用权重，每个视图只计算一次描述符。粗网格64维单位描述符进行全局最近邻检索，细网格在13×13窗口内软坐标求和，RoMa-Ω 做局部精炼。每条边虽不再重算完整网络，但邻接边数量及全局注意力仍随规模增长。
2. **源射线 star。** 一个源像素 k 与邻视图中的连续目标坐标共享一项深度 D。重投影残差由源反投影、相对位姿、目标相机投影减目标匹配获得。式(2)使用匹配权重、Cauchy 鲁棒损失及按视图可变尺度的 log-depth 先验。尺度自由的正则不等于公制尺度测量。
3. **GPU BA。** 各射线深度彼此没有直接耦合，Gauss-Newton 深度 Hessian 是对角块；Schur complement 可独立并行消元，约化后的相机系统再分解求解。规则的观测张量使内核可融合，减少 scatter/gather；论文最多20次 LM。可自由估计焦距、主点和径向畸变；滚动快门通过邻帧旋转模型及候选读出时序优化，不是任意运动畸变都能纠正。
4. **固定相机稠密深度。** 论文另外以完整匹配求每个深度，按残差噪声校准曲率估计的不确定性，融合跨视角一致候选（加权中位数，附录 B–C）。误差尾比高斯重：13个ETH3D有真值位姿的场景中1.96σ内实际82%而非95%；融合 σ 用于排序，不当作安全保证。
5. **训练。** 附录 A 为 VGGT-Ω adapter/head 51.1M可训练参数（26.7M adapter），7数据集，90k steps、4张5090共49h（含验证）；推理 BA 不参与反传。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as dmap CLI
  participant R as pipeline.reconstruct
  participant F as scene.run_front_end
  participant M as matcher
  participant S as dsolve
  participant E as write_model/write_depths
  U->>R: cli.main → command → reconstruct
  R->>R: 校验权重、照片/视频、相机和配置
  R->>F: matched_inputs：读取并初始化
  F->>M: view_caches、decode 与 refine
  M-->>F: warps、certainty、初始几何
  F-->>R: dense.front_end_inputs
  R->>S: register：dense.dense_ba / prepare / solve
  S-->>R: 优化参数与深度
  R->>E: 输出 COLMAP、深度和点云
  E-->>U: metrics/config/timings/poses
```

核对固定官方提交（[源码归档](../../sources/repos/dmap.md)）。普通 `dmap reconstruct` 的 `write_fused_cloud` 对 joint BA 深度用等权固定 gate，不直接执行论文附录 C 的置信融合协议；评测 CLI 另用 benchmarks/prep.py、run.py、score.py 与 YAML。公开训练代码尚未发布。

## 工程实践

- 推荐先固定相机模型及采样：照片可用 SIMPLE_RADIAL，视频可设 fps 和 sequential；手机变焦/不同内参不宜错误地共享相机参数。
- 输出相机坐标 x右/y下/z前；poses.npz 是 world_from_cam，COLMAP 存反向；深度为 z-depth 而非沿射线距离，公开 CLI 世界尺度不是公制。对齐已知标尺或传感器外参后再用于机器人。
- 对大场景逐项记录图像筛除/注册分母、段落重叠、AUC/ATE、点云完整性、分段耗时、GPU峰值及真实尺度误差。基于测量进行碰撞网格构建，不能用点云或渲染效果代替物性。
- 源码 Apache-2.0；配套三种匹配头与骨干各为非商业许可（Pi4 CC BY-NC，LoopMap/VGGT-Ω FAIR NC），需要 CUDA；官方测试 RTX4090、5090、GH200，未验证 RTX3070 8GB。权重文件大小不等于运行显存。

## 评测

以下为作者报告，单 RTX5090（官网 walkthrough 另为GH200），未独立复现模型或数据集。

| 条件 | 结果 |
|---|---|
| ETH3D 25场景，VGGT-Ω init / DMap / HR | AUC@1° 22.97/86.97/88.64%；1.5/3.9/8.8s/scene |
| Texture-Poor 840 bags | AUC@3° 66.33%，1.6s/bag；初值3.68%，0.3s |
| TUM RGB-D fr1 9序列，未标定 | 初始化6.1cm，DMap 2.2cm，滚动快门1.0cm；经 Sim(3) 对齐 |
| ETH3D-SLAM 8序列 | ATE 0.5cm，平均23s/序列 |
| ETH3D 13场景稠密点云（估计位姿） | 相似变换与刚体ICP对齐激光扫描后，融合中位0.42cm、均值0.70cm；BLASt3R 2.99/6.55cm |
| BA 同输入、TUM fixed intrinsics、L2 | 11.5ms/iteration 对 DROID-SLAM 100ms（8.70倍）；非标定 13.4ms 对 DroidCalib 1235ms（92.16倍） |
| Eyeful Tower kitchen 6042照片 | BA 27.3s/20次约19GiB；全流程约1167s，匹配1117s，非实时 |
| 官网 GH200 示例 | 1024照片、4710万观测，32轮 LoopMap 302s/29.2cm；4轮初值+DMap 86.8s/4.6cm。截图42.3s不代表最终耗时 |

表1的AUC是误差阈值曲线面积而非“88.64%相机具备绝对厘米精度”；表9中的厘米结果经过扫描对齐，只计扫描有证据的点。大规模后端近线性不能推导整条流水线近线性。

### 本地可复核部分

直接运行上游 weights.py list；3个 matcher 文件以 HF API 的固定版本 LFS 哈希/体积和代码注册表逐项相等（未下载大文件）；NumPy 执行原始 eval/metrics.py 三个函数的7项隔离测试通过。没有运行 PyTorch/Triton/CUDA、GPU BA、完整模型或真机扫描。

## 结论

将基础模型与几何求解器明确分层，比把局部优化隐式交给更大的模型更适合高精度离线重建。

- 先验证初值是否落在合理收敛域，严重错误位姿可能导致 BA 收敛到错误解。
- 重用一份多视图特征按边解码匹配；单独看 matcher 与 solver 开销。
- 把相机模型、置信度和可解析的几何残差保留为明确的推理接口。
- 测深度时区分 per-scene/per-image 尺度对齐，以及坐标/ICP 对齐误差。
- 开源代码与实际可商用的端到端权重不是一个概念。

## 局限与风险

论文 §4.3 的 Pi3X 自己初始化 AUC 降约2.9分，单个场景姿态严重错误导致无法恢复。受多视角覆盖、静态场景假设与相机运动模型约束，不应承诺任意视频都能恢复。全部基准为离线重建/对齐评测，并非机器人在线 SLAM 闭环。公开源码与权重支持推理和 pose benchmark，完整匹配头训练尚未发布。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [Gauss–Newton](../methods/gauss-newton.md)
- [LoopMap](./paper-loopmap.md)：循环前馈初值与可选骨干
- [COLMAP](./colmap.md)：经典稀疏SfM、BA与多视角重建

## 推荐继续阅读

- [Real2Sim 纵深 Stage 1](../../roadmap/depth-real2sim.md)
- [导航纵深 Stage 1](../../roadmap/depth-navigation.md)：对比离线重建和实时状态估计。

## 参考来源

- [31页论文及 A–K 附录核对](../../sources/papers/dmap_arxiv_2612_35478.md)
- [源码、CLI、权重与许可证](../../sources/repos/dmap.md)
- [官网实际运行示例及公开资源](../../sources/sites/dmap.md)
