---
type: entity
status: complete
project_id: genmo-mochi-2
venue: "Genmo Technical Report (2026-12-14)"
project: https://www.genmo.ai/blog/mochi2
updated: '2026-12-17'
tags:
- paper
- world-model
- world-action-model
- dexterous-manipulation
summary: Genmo 的 45B 稀疏因果视频世界模型，以同一主干支持动作条件模拟和从潜特征直接解码机器人命令；公开报告与演示，未核实到 Mochi 2 权重或代码。
original:
- ../../sources/papers/genmo-mochi-2.md
sources:
- ../../sources/papers/genmo-mochi-2.md
related:
- ../concepts/world-action-models.md
- ../methods/generative-world-models.md
- ../tasks/manipulation.md
- ./paper-fast-wam.md
---

# Mochi 2：用下一帧预测学习通用机器人控制 | Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence

## 一句话定义

Genmo 的 Mochi 2 以同一个 45B 稀疏视频主干做两件事：给动作，模拟接下来会看到什么；给任务，直接从预测的潜特征读出动作，不必先渲染 RGB 再识别运动。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MoE | Mixture of Experts | 提高视频主干容量，单次预测只激活部分专家 |
| DMSD | Distribution-Matching Self-Distillation | 训练时用额外条件指导少步学生，减少推理模型调用 |
| IK | Inverse Kinematics | 将统一的末端目标转换为具体机体的关节目标 |
| WAM | World Action Model | 本例用预测未来的特征生成动作，而非要求先生成可见视频 |

## 为什么重要

没有动作标签的人类视频也能监督未来观测；同步遥操作数据进一步告诉模型哪些画面变化对应哪些指令。Mochi 2 的关键是保留生成主干参与闭环控制，而不是拿生成视频训练完另一套策略后就丢掉主干。

| 项 | 内容 |
| --- | --- |
| 机构 | Genmo |
| 一手资料 | 2026-12-14 官方发布，45 页技术报告 |
| 开放状态 | 报告与演示已公开；未见 Mochi 2 代码、权重或公开 API |

## 核心机制

1. **训练原料**：人类第一视角视频、手持夹爪、机器人轨迹与视频，覆盖 70 多种人或机器人本体配置。每条样本都监督视频，只有通过标定和对齐的轨迹才带同步动作、本体反馈。
2. **共享主干**：因果视频 VAE 将多视角数据压成潜块。块内双向注意，块间因果注意；先单块、再长上下文、最后 DMSD 把 40 步基线压到 3–8 次模型求值。冻结主干后训练动作头和值头；后者估计任务进度与完成，不是 Bellman critic。
3. **两条部署路径**：Simulate 接收给定动作，生成后续视频与本体状态；自回归模拟只有起点来自真实观测。Act 从任务条件潜特征解码动作，用执行后取得的实际观测更新缓存。流水线模式只把尚未执行的后缀追加到队列；不把已经承诺的前缀发第二遍。

```mermaid
flowchart LR
    data["无动作视频 + 同步机器人轨迹"] --> backbone["块因果视频主干"]
    backbone --> distill["DMSD 少步蒸馏"]
    distill --> frozen["冻结的预测特征"]
    frozen --> sim["Simulate：给动作，预测画面与本体状态"]
    frozen --> act["Act：给任务，直接解码动作"]
    frozen --> value["价值头：进度、完成与偏好"]
    act --> robot["原生关节目标或 IK 解码"]
    robot --> obs["新真实观测更新历史"]
    obs --> frozen
```

图据报告 §3–4；无公开实现，因此不是源码运行时序图。

## 工程实践

**先对动作接口，再谈推理频率。** 附录 A 的统一向量为左右各 17 维（零基索引）：

| 字段 | 左臂 | 右臂 | 含义 |
| --- | --- | --- | --- |
| 末端位置 | 0–2 | 17–19 | 米 |
| 末端旋转 | 3–8 | 20–25 | 连续 6D 旋转表示 |
| 平行夹爪 | 9 | 26 | 归一化开度 |
| 灵巧手 | 10–16 | 27–33 | 规范化手指槽；由存在掩码屏蔽不支持的通道 |

每侧平行夹爪与灵巧手槽互斥。YAM 实机可直接输出 14 维关节/夹爪目标，24 Hz 播放、100 Hz 插值；G1 经机体 IK 变成 26 维（14 个臂关节目标 + 12 个手部闭合坐标），11 Hz 播放、110 Hz 插值、手臂指令以 250 Hz 重发。这些频率不等于每秒模型前向次数。报告 Table 1 的 p50 是 GPU 推理加网络：单 B200 优化后 1,194 ms，四张 B200 443 ms；不代表传感器到电机的完整时延或尾时延。

## 实验与评测

| 评测 | 作者报告 | 应怎么读 |
| --- | --- | --- |
| MolmoSpaces 仿真 | 59.59%；5,284/8,915 回合成功 | 59.59% 是九套件等权平均，不是分子除以总回合；作者使用初始画面和元数据让 VLM 扩写提示 |
| YAM 与 G1 真机 | 56 个 YAM 任务/物体条件、21 个 G1 任务在最多两次尝试内完成 | 操作者给阶段提示，不遥操作、不设路点；不是首试成功率或自主长程规划验收 |
| YAM 动作条件模拟 | 40 个留出回合，120 秒处末端误差中位数 1.2 cm；无动作条件 22.7 cm | 从生成视频用动作头估计末端位置，与实录对比；不是真机跟踪误差 |
| WorldJudge | 9 个公开对比模型中首位，1154.2 Elo | 作者组织的匿名视频比较，不是机器人任务成功率 |
| 想象内策略改进 | MolmoAct2 由 45% 到 55% | 是 40 任务的想象评测，经模型判断，未据此验证实机提升 |

## 与其他工作对比

- **对比 [Fast-WAM](./paper-fast-wam.md)**：Fast-WAM 关注测试期是否需要显式生成未来视频；Mochi 2 保留同一 45B 稀疏因果视频主干，同时支持给动作生成视频（Simulate）与从预测潜特征直接解码动作（Act），无需先渲染 RGB 再做动作识别。
- **对比视频生成与策略微调范式**：在 WorldJudge 匿名视频对比中位居 9 个公开对比模型首位（1154.2 Elo），且在 40 任务的想象评测中将 MolmoAct2 从 45% 提升至 55%，但后者经模型判断而非实机复测。

## 局限与风险

G1 实验锁定其余身体关节并用被动安全吊架，证据限于站立或坐姿操作，不能当作人形移动操作验证。高形变和接触敏感物体更不稳定。官方部分视频删除推理等待，不能按标注播放倍速倒推端到端节拍。当前不具备公开权重和执行代码可供独立复现，本页未运行模型。

## 结论

把视频预测与动作解码接在同一主干上，能用更多无动作视频学习表示；但从生成视频、仿真成功，到无阶段提示的真机闭环，是三套不同的能力验证。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md) · [生成式世界模型](../methods/generative-world-models.md)
- [机器人操作](../tasks/manipulation.md) · [Fast-WAM：对照推理时是否需要显式视频预测](./paper-fast-wam.md)

## 参考来源

- [Genmo 一手归档与全文核对](../../sources/papers/genmo-mochi-2.md)

## 推荐继续阅读

- [Genmo 技术报告](https://www.genmo.ai/blog/mochi2/mochi2.pdf) · [官方发布页与演示](https://www.genmo.ai/blog/mochi2)
