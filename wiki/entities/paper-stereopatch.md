---
type: entity
tags: ['paper', 'depth', 'manipulation', 'perception', 'rgbd']
status: complete
updated: 2026-09-16
arxiv: "2609.15509"
code: https://github.com/YananZHOU5555/stereopatch
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ./paper-proxidex.md
  - ../concepts/visuo-tactile-fusion.md
  - ../overview/vla-deploy-12-papers-technology-map.md
project_id: stereopatch
original: ../../sources/papers/stereopatch_arxiv_2609_15509.md
sources:
  - ../../sources/papers/stereopatch_arxiv_2609_15509.md
  - ../../sources/repos/stereopatch.md
  - ../../sources/sites/stereopatch.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md
summary: "StereoPatch（arXiv:2609.15509）：把注册后的度量深度绑定到动作预测所用的 RGB patch，非对称 cross-attention 融合，消解控制相关几何歧义。"
---

# StereoPatch（arXiv:2609.15509）

**StereoPatch**（*StereoPatch: Patch-Aligned RGB-Depth Fusion for Spatial Perception in Robot Manipulation*，[arXiv:2609.15509](https://arxiv.org/abs/2609.15509)，[项目页](https://aus.bot/research/stereopatch/)，[代码](https://github.com/YananZHOU5555/stereopatch)）由悉尼大学团队提出；相关策展入口见 [具身智能小站 12 篇盘点](../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md)。

## 一句话定义

**把注册后的度量深度绑定到动作预测所用的 RGB patch，非对称 cross-attention 融合，消解控制相关几何歧义。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB-D | RGB + Depth | 彩色图与深度融合 |
| Patch | Image Patch | 与策略骨干对齐的图像块 |
| CA | Cross-Attention | 跨模态注意力融合 |
| Sim2Real | Simulation to Real | 仿真到真机 |

## 为什么重要

- 外观相似场景可能因高度/位置/接触几何不同而需不同动作；深度需与策略看的 patch 对齐。
- 开源结论：公开论文、报告和项目页源码；未在所核对仓库确认训练/部署源码或模型权重。
- 与 [12 篇技术地图](../overview/vla-deploy-12-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    A["顶视标定立体相机 → Fast Foundation Stereo 生成配准的度量深度图 Z_t<br/>(参考 RGB 帧 I_t)"] --> B
    subgraph ENC["冻结编码器，共享 H_p × W_p 补丁网格 (§III-B)"]
        B["RGB 分支：DINOv3 + 可训练投影 Π_R → R⁰"]
        C["深度分支：DeFM + 可训练投影 Π_D → D⁰"]
    end
    A --> C
    B --> D["去掉前缀 token，仅保留空间补丁 token（共索引）"]
    C --> D
    subgraph FUSE["两个融合块 ℓ=0,1 (§III-C)"]
        D --> E["RGB 与深度各自自注意力"]
        E --> F["非对称交叉注意力：RGB 补丁作 query，深度补丁作 key/value<br/>分数加可学习 2-D 相对位置偏置 B（行/列偏移），对全部深度位置做全局注意力"]
        F --> G["残差 + FFN 更新 RGB 场；深度场只经自身自注意力更新"]
    end
    G --> H["StereoPatch tokens T^sp（第 2 块后的 RGB 场，保留 RGB 补丁地址）"]
    H --> I
    W["腕部相机视觉 token T^w"] --> I
    S["关节与夹爪状态嵌入 e_s(s_t)"] --> I
    I["拼接观测序列 O_t = [T^sp ; T^w ; e_s(s_t)] (§III-D)"] --> J["动作策略 π_φ：ACT（并行动作查询解码）或 Diffusion Policy（迭代去噪）"]
    J --> K["动作块 A_t = [a_t … a_t+H-1]"]
    L["各策略原有的行为克隆损失 L_π 端到端训练投影、融合块、腕部/状态编码器与策略；无对应或辅助融合损失"] -.-> J
```

图依据：论文 §III-A 至 §III-D、Fig. 2 / Fig. 3、式 1–7

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.15509](https://arxiv.org/abs/2609.15509) |
| **开源** | 项目页源码公开；策略训练/部署未验证 |
| **要点** | patch 级 RGB–Depth 绑定 + 非对称 cross-attention；固定仓库是 Astro 网页与媒体。 |
| **文内指标** | 三套仿真及六项真机；按下列表格口径读闭环成功率。 |


## 源码运行时序图

不适用：作者仓库固定快照公开的是 Astro 项目站点而非机器人策略实现。上面的机制图来自论文 §III，不代表验证过可运行的训练、权重或部署。

## 工程实践

先校准顶视双目和深度到 RGB 的像素注册，再用两个冻结编码器各自的 patch stride 选输入尺寸。论文默认 640×320 RGB、20×40 个 patch，不能仅把深度张量形状改成相同就当作已配准。部署仍需量测相机到动作发出的总延迟。

## 实验与评测

- **仿真（表 I）：** RoboMimic、RoboFactory、BEHAVIOR-1K 设置不同，本文内部配置每任务 100 次；RoboMimic 基线来自已发表协议而非统一重跑。BEHAVIOR-1K 开收音机的 DP 是 61/100，StereoPolicy-DP 为 42/100。
- **真机位置（表 II）：** 相同编码器、网格和动作头对比，未见摆放为 32/40 对 patch MLP 的 22/40，未见抓取为 59/74 对 32/74；分别是 +25.0 与 +36.5 个百分点。相机对比（表 III）为重新采集并单独训练，不是同一策略换相机。
- **接触/精度（表 IV–VI）：** ACT 单碗抽取 69/80 对 patch MLP 的 64/80；DP 插销中间网格 26/72，最细网格反降至 18/72；ACT 完成野餐袋两阶段任务 7/24，首目标抓到 15/24，不应把首目标计作完成。

## 与其他工作对比

- 横向索引见 [12 篇技术地图](../overview/vla-deploy-12-papers-technology-map.md)。

## 结论

共享的 patch 地址让深度证据可按位置和内容被检索；不是固定一对一融合，也不改变 ACT 或 Diffusion Policy 的动作学习目标。在所测 PiPER 任务上收益以受控特征对比为证，不推及所有传感器与机体。

## 局限与风险

30 Hz 图是 RTX 5090 上热身后、batch=1 的分阶段计时预算，p50/p95 的分量和不等于实测端到端分位数；还未计传输、排队与抢占。静态网页视频不是成功次数或独立复现实验。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)
- [paper-proxidex](./paper-proxidex.md)
- [visuo-tactile-fusion](../concepts/visuo-tactile-fusion.md)

## 参考来源

- [stereopatch_arxiv_2609_15509.md](../../sources/papers/stereopatch_arxiv_2609_15509.md)
- [wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md](../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md)
- [arXiv:2609.15509](https://arxiv.org/abs/2609.15509)
- [arXiv PDF](https://arxiv.org/pdf/2609.15509)：正文 §I–V、图 1–13 和表 I–VI；见来源归档

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.15509)
- [项目页](https://aus.bot/research/stereopatch/)
- [https://github.com/YananZHOU5555/stereopatch](https://github.com/YananZHOU5555/stereopatch)

