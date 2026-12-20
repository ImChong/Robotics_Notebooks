---
type: entity
project_id: paper-roboforcing
arxiv: "2612.28590"
code: https://github.com/UNIA0735/roboforcing-code
status: complete
updated: 2026-12-20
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
| MoE | Mixture of Experts | 根据输入选择部分专家参与视频预测 |
| DMD | Distribution Matching Distillation | 将因果教师的生成能力蒸馏到少步学生 |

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

## 结论

**统一的二维关键点可以为不同本体提供视频预测条件，模型验收应同时检查画面保真和动作跟随。**

1. 接入新本体时，先验证每帧相机位姿、关键点坐标和动作轨迹的投影是否对齐，再比较生成质量。
2. 对流式推理分开计数预填充、逐块去噪和缓存写入。表 1 的 101 次块前向用于比较计算路径，实际帧率要在固定硬件和输入下单独实测。
3. 比较蒸馏方法时并报画面 PSNR 和动作关键点误差。Causal-DMD 相对 Causal-CD 在总体 PSNR 上的成对中位变化为负，在人手子集的关键点误差上则有所改善。

## 工程实践

公开推理需要将模型权重和配套的视频编码器、文本编码器等组件组装到同一模型目录。对比性能时记录后端、推理步数与输出帧数。

## 源码运行时序图

下图静态核对了 README 的 `-m lingbot_video.runner` 图像到视频示例，命令以首帧和文本为输入。[官方推理说明](https://github.com/UNIA0735/roboforcing-code/blob/c2254898449131f89253bd22ff39e02a6c2c2644/README.md#inference) · [运行入口](https://github.com/UNIA0735/roboforcing-code/blob/c2254898449131f89253bd22ff39e02a6c2c2644/lingbot_video/runner.py)

```mermaid
sequenceDiagram
  participant Run as lingbot_video.runner
  participant Backend as inference_backend
  participant Pipe as 模型推理管线
  participant Output as _save_frames
  Run->>Backend: 解析运行引擎与负面提示
  Backend-->>Run: 返回引擎和提示参数
  Run->>Run: _load_pipe 装载检查点与管线
  Run->>Pipe: 传入首帧、提示、帧数和去噪步数
  Pipe-->>Run: 返回生成帧
  Run->>Output: 由主进程提取帧并写输出视频
```

## 局限

总参数 30B、每 token 激活约 2.9B，二者不可互换；PSNR 是画面保真，不是策略成功率、抓取力精度或碰撞验收。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md)
- [Action Chunking](../methods/action-chunking.md)

## 参考来源

- [原文与源码核对记录](../../sources/papers/paper-roboforcing.md)

## 推荐继续阅读

- 结合 §3.6 和表 1 核对块前向的计数，再看表 2–5 的画面和关键点指标。[作者原文 v1](https://arxiv.org/abs/2612.28590v1)
