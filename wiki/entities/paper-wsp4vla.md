---
type: entity
project_id: wsp4vla
tags: [paper, vla, weight-space-programming, model-editing, snu]
status: complete
updated: 2026-12-28
arxiv: "2612.41035"
project: https://dsba-lab.github.io/WSP4VLA/
code: https://github.com/DSBA-Lab/WSP4VLA
repository_owner: DSBA-Lab
original: ../../sources/papers/wsp4vla_arxiv_2612_41035.md
sources:
  - ../../sources/papers/wsp4vla_arxiv_2612_41035.md
  - ../../sources/repos/wsp4vla.md
  - ../../sources/sites/wsp4vla.md
related:
  - ../methods/vla.md
  - ../methods/robot-policy-learning.md
  - ./weight-space-programming.md
  - ./paper-smolvla.md
  - ./paper-x-vla.md
  - ./libero-benchmark.md
summary: "用同一物理状态的清晰和扰动视觉特征，闭式更新一个视觉投影，区分跨任务复用编辑规则和直接复用更新，并测量旧技能保持。"
---

# WSP4VLA：跨任务权重空间编程

## 一句话定义

不重新训练整个 VLA，而是用同状态清晰、退化图像拟合一个视觉投影的校正矩阵；重点衡量更新能否转移及不破坏旧技能。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WSP | Weight Space Programming | 权重空间编程 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| LLM | Large Language Model | 生成编辑程序 |
| CI | Confidence Interval | 置信区间 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 首尔大学（Seoul National University）DSBA Lab |
| 输入 | 同一物理状态下的 clean/扰动图像对，可选腕相机与额外参考观测 |
| 输出 | 与单一视觉投影同尺寸的加性权重 Δ |
| 部署 | 修改后的原 VLA 接受通常观测与任务，输出动作块；不需要在线 LLM 或清晰参考图 |

## 为什么重要

直接移植已经拟合的更新很可能失败，即使数学程序能够跨任务、跨模型复用。视觉鲁棒性提升与原技能保持不是同一指标；只优化受扰动成功率可能损伤正常运行。

## 核心原理与流程总览

设 W 为原线性投影，X 为扰动输入特征，C 为匹配清晰特征，R=(C−X)Wᵀ，K 为需要保持的清晰/腕部/参考特征。拟合 Δ，使 ||XΔᵀ−R||²/q + 2||KΔᵀ||² + λ||Δ||² 最小（q 为每清晰帧的扰动副本数）。Cholesky 解正则方程 HΔᵀ=XᵀR/q，H=XᵀX/q+2KᵀK+λI。λ 取行范数中位数平方；联合更新应池化数据后一次求解，不是平均各任务更新。模型原有特征和其余权重固定。

```mermaid
flowchart TD
  A["原始 VLA 和同状态图像对"] --> B["捕获视觉投影输入"]
  B --> C["清晰输出作为校正目标"]
  B --> D["清晰及腕部参考保护"]
  C --> E["池化任务并闭式求解"]
  D --> E
  E --> F["加性更新单一投影"]
  F --> G["独立初态闭环测试"]
  G --> H["恢复及原技能保持"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant R as benchmarks.rollout
  participant S as environment
  participant P as Policy
  participant F as benchmarks.fit
  participant E as edit.fit
  R->>S: reset 初态并采集观测
  R->>P: actions 生成动作块
  R->>S: 执行动作并获取下一状态
  R->>R: 保存校准 NPZ
  F->>P: features 前向钩子采样投影输入
  F->>E: Calibration 和 References
  E-->>F: Cholesky 解 delta
  F->>F: save_update 保存 base digest
  R->>P: apply_update 核验并加载
  R->>S: 配对 clean 和扰动闭环评估
  R->>R: 保存结果 CSV
```

官方示例为 CPU 单环境适配器；复算脚本不需要仿真器。

## 评测与结果

| 对比 | 作者结果和条件 |
|---|---|
| SmolVLA 旋转 | 12任务、960轮：原59.6%，三源任务直接复制58.0%，新任务重算77.7%；同角度复制54.9% |
| X-VLA blur（32校准任务） | 8/64→独立44/64、联合50/64；差值95% CI 包含0 |
| X-VLA blur（16无校准图任务） | 0/32→21/32，原 clean 32/32全部保留；非共享场景5/10 |
| Meta-World shadow+occlusion | 20/96→独立46/96、联合29/96；联合明显更差 |
| X-VLA translation | 13/32→15/32，clean全保留；取消保护29/32但 clean仅10/32，同初态双成功9/32 |
| 总体 | 单变化已知时8设置7改善，3个改善设置的 clean 总成功率下降 |

## 不同编辑设置对比

SmolVLA 的旋转实验对照了直接复制权重差值与按目标任务重算。X-VLA 和 Meta-World 的联合校准结果说明，在同一模型内合用更新时仍需分任务核验扰动恢复和原任务保持。

## 工程实践

拟合不需要专家动作标签或反向传播，但需要状态配对（实机采集可能有运动误差）。SmolVLA 单矩阵960×12288，X-VLA 1024×2048；不要直接搬运不同模型 Δ。公开 CPU 代码锁定四种基础 checkpoint 与动作预测/执行50/10、10/5、30/30、50/50，不代表控制 Hz。公开 CSV 实际复算表与图全部一致；没有运行模型或者物理闭环。仓库根未见许可证，按权利范围使用，不称 MIT/Apache 开源。

## 局限与风险

- 六次编辑会话只评估一个事先选出的候选；不能估计 LLM 普遍产出泛化程序的概率，提示已包含 ridge 示例。
- 任务可能在预训练出现；无校准图并不等于无历史任务经验。联合任务及扰动实验并非独立。
- 只有 LIBERO/Meta-World 仿真；没比较完整微调成本、连续多次编辑、真机效果。clean 输出约束不保证动作安全。

## 结论

该研究最有价值的是把权重更新移植与程序复用拆开，在配对试验中同时测试恢复和保持。

- 同状态配对可以用重放校验，避免把物体变化误作视觉扰动。
- 优先复用编辑程序，再测试可否共享更新，不假定复制 Δ 有效。
- 以同初态、同噪声种子的独立闭环结果验收；不要只看成功率总数。
- 验证 clean 保持以及两条件双成功，先小范围回滚再上线。

## 关联页面

- [权重空间编程](weight-space-programming.md)
- [SmolVLA](paper-smolvla.md)、[X-VLA](paper-x-vla.md)
- [VLA](../methods/vla.md)、[机器人策略学习](../methods/robot-policy-learning.md)
- [LIBERO](libero-benchmark.md)

## 参考来源

- [完整论文核读](../../sources/papers/wsp4vla_arxiv_2612_41035.md)
- [官方仓库核查](../../sources/repos/wsp4vla.md)
- [项目页核查](../../sources/sites/wsp4vla.md)

## 推荐继续阅读

- [官方代码与复算入口](https://github.com/DSBA-Lab/WSP4VLA)
- [论文 v1](https://arxiv.org/abs/2612.41035v1)
