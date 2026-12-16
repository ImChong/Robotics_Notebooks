---
type: entity
project_id: supermimic-perceptive
project: https://github.com/mode1223345/SuperMimic-perceptive
code: https://github.com/mode1223345/SuperMimic-perceptive
repository_owner: mode1223345
tags: [repo, supermimic, humanoid, heightmap, world-model]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/supermimic-perceptive.md
sources:
  - ../../sources/repos/supermimic-perceptive.md
related:
  - ../methods/model-based-rl.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../comparisons/acp-supermimic-php.md
summary: "SuperMimic-perceptive 是 G1 仿真高程图原型，先通过重建训练 32 维编码器，再冻结并在 actor、critic 与世界模型之间共享。"
---

# SuperMimic-perceptive：冻结共享的高程图编码器 | Frozen Shared Heightmap Encoder for Perceptive SuperMimic

## 一句话定义

这是基于非官方 SuperMimic 复现的 G1 感知实验。它先在仿真局部高程图上训练自编码器，再拿同一个冻结编码器给策略、价值网络和世界模型使用。

## 英文缩写速查

- **AE**（Autoencoder）：编码再重建输入的自编码器。
- **RMSE**（Root Mean Square Error）：此处衡量重建高度误差，不是控制成功率。

## 为什么重要

几何编码先学会压缩高程图，可以降低下游重复提取地形特征的开销。但如果台阶边沿在压缩中变平，应先判断它是否仍保留控制所需细节，而不是只看整图平均误差。

## 核心机制

输入的两个通道为相对高度及有效性掩码，形状 `[B,2,15,23]`，压成 32 维。预训练损失为有效格子的高度均方误差与有效性分类损失。进入控制训练后不使用 AE 解码器或重建损失；同一个冻结编码器应用到不同网络。冻结参数不阻断地图输入对预测位姿的梯度。同一想象步可复用编码，位姿变化后则重新查图。

```mermaid
flowchart LR
    A["仿真真值局部高程图与有效性"] --> B["AE 预训练与验证重建"]
    B --> C["冻结 32 维编码器"]
    D["当前或想象位姿"] --> E["查询局部高程图"]
    E --> C
    C --> F["actor、world model、critic"]
```

## 工程实践

`Pretrain.py` 用独立验证重建损失选 checkpoint；`Ae.py` 装入并冻结编码器；`train.py` 将同一实例交给三个网络。下游保存的权重带编码器以及哈希，不应把独立编码器基线 checkpoint 强行恢复成共享 AE 实验。

### 源码运行时序

```mermaid
sequenceDiagram
    participant P as Pretrain.py
    participant A as Ae.py
    participant T as train.py
    participant M as 地图与控制模型
    P->>A: sample_maps 并优化重建损失
    A-->>P: 验证与保存编码器
    T->>A: load_encoder 并冻结
    A-->>T: 返回编码器与元数据
    loop 仿真采集及想象更新
        T->>M: 用当前或预测位姿查询局部地图
        M->>A: 编码地图并向策略、价值和动力学供特征
    end
```

## 实验与评测

作者正式候选用 65,536 个训练、8,192 个验证地图；独立随机台地重建 RMSE 12.16 mm，边缘 29.29 mm。控制比较为平地／台阶各两种地图编码方案，单个种子，装置与训练预算按作者实验计划固定。仓中曲线及 JSON 是 2026-10-24 历史快照，不能据此宣布控制胜出或训练加速。

## 局限

输入是仿真已知静态地形，没有真实深度、里程计或在线地图重建。共享、冻结和预训练同时变化，不能单独归因；台阶边缘误差大于总体误差。仓库沿用 MIT 许可与上游署名，第三方资产另看原许可。本次是静态核查，不是复跑。

## 关联页面

- [模型强化学习](../methods/model-based-rl.md)
- [障碍地形感知](../tasks/stair-obstacle-perceptive-locomotion.md)
- [世界模型跑酷方案对照](../comparisons/acp-supermimic-php.md)

## 参考来源

- [官方仓库固定提交](https://github.com/mode1223345/SuperMimic-perceptive/tree/3d38bacbaf5bee7e782bdada6a6da678264d0bfa) · [方法和对照条件](https://github.com/mode1223345/SuperMimic-perceptive/blob/3d38bacbaf5bee7e782bdada6a6da678264d0bfa/Ae.md) · [来源归档](../../sources/repos/supermimic-perceptive.md)。

## 推荐继续阅读

先看 `Ae.md` 的训练配置和控制对照，再对照 `Ae.py` 核查冻结与参数保存。最后分开验收重建误差、仿真控制与真实感知适配。
