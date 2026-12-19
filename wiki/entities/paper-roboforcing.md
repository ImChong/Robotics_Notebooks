---
type: entity
project_id: paper-roboforcing
arxiv: "2612.28590"
code: https://github.com/UNIA0735/roboforcing-code
status: complete
updated: 2026-12-19
tags: [robotics, generative-world-models, action-chunking]
summary: "用像素平面的关键点轨迹将人手和机械夹爪的动作统一成视频预测条件。"
original: ../../sources/papers/paper-roboforcing.md
sources:
  - ../../sources/papers/paper-roboforcing.md
related:
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
---

# RoboForcing：跨本体流式动作条件视频世界模型 / RoboForcing: Streaming Action-Conditioned World Models across Embodiments

## 一句话定义

用像素平面的关键点轨迹将人手和机械夹爪的动作统一成视频预测条件。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| PSNR | Peak Signal-to-Noise Ratio | 预测帧与目标帧的像素保真度 |

## 为什么重要

人手和夹爪没有同一套关节坐标，但在各自画面上都能标出与物体交互的位置。统一投影接口让同一视频模型可以利用两类资料。

## 方法与核心原理

按每帧相机位姿投影关键点，混合人和机器人交互视频训练 MoE 视频扩散模型；再从因果教师蒸馏更少步的流式后继帧生成器。

```mermaid
flowchart TD
  N0["人手与夹爪关键点"] --> N1
  N1["按相机位姿投影为二维轨迹"] --> N2
  N2["动作条件视频模型"] --> N3
  N3["少步因果生成未来帧"]
```

## 评测与对比

训练池 7,227 小时、618 万片段。99 个留出案例中，四步 Causal-DMD 相对四十步因果教师的逐样例全帧 PSNR 中位增益为 0.45 dB，63/99 增益为正。

### 原文补充核对

§3.6 和表 1 中，81 帧对应首帧加 20 个四帧潜块；学生 101 次 block forward = 1 次预填充 + 20×（4 次去噪 + 1 次 KV 写入），教师 1621 次含每步双分支 CFG。这是约 16 倍的前向次数差，不是画面帧率或墙钟速度。表 2–5 中，最终 Causal-DMD 相对 Causal-CD 的成对 PSNR 中位变化为 −0.28 dB，但在人类子集 30 个案例上的归一化手部关键点误差中位降 0.006，23/30 改善。

## 工程实践

下面是公开入口的静态调用顺序，不是运行结果。

```mermaid
flowchart TD
  N0["解析推理参数"] --> N1
  N1["检测后端依赖"] --> N2
  N2["选择后端引擎"] --> N3
  N3["装配负面提示参数"]
```

## 局限

总参数 30B、每 token 激活约 2.9B，二者不可互换；PSNR 是画面保真，不是策略成功率、抓取力精度或碰撞验收。

## 关联

- [Generative World Models](../methods/generative-world-models.md)
- [Action Chunking](../methods/action-chunking.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.28590v1) · [核对记录](../../sources/papers/paper-roboforcing.md)
- [固定版本的源码入口](https://github.com/UNIA0735/roboforcing-code/blob/c2254898449131f89253bd22ff39e02a6c2c2644/lingbot_video/inference_backend.py)（静态核对，未执行）
