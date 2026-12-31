---
type: entity
project_id: gram-geometric-relational-action-model
arxiv: "2612.40603"
project: https://xpeng-robotics.github.io/gram/
tags: [paper, vla, world-model, geometry, manipulation, hkust, xpeng]
status: complete
updated: 2026-12-31
summary: "GRAM 将手与任务目标的双目几何关系解耦为关系和动作提议 token，辅助 VLA 正确利用 3D 空间而非只依赖预测视觉目标；在 RoboCasa-Geom 和 IRON 上评测。"
original: ../../sources/papers/gram_arxiv_2612_40603.md
sources:
  - ../../sources/papers/gram_arxiv_2612_40603.md
  - ../../sources/sites/gram.md
  - ../../sources/repos/gram.md
related:
  - ../methods/vla.md
  - ../methods/stereo-matching-foundation-models.md
  - ./paper-dial-latent-world-vla.md
---

# GRAM：面向机器人操作的几何关系动作模型

## 一句话定义

通过显式分解手与目标的 3D 几何关系、再预测一组动作锚点，让带预测视觉目标的 VLA 更充分利用几何信息，缓解空间外推时的学习捷径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GRAM | Geometric Relational Action Model | 显式几何关系与动作提议模型 |
| VLA | Vision-Language-Action | 视觉、语言与机器人动作联合策略 |
| VLM | Vision-Language Model | 编码视觉观察、指令与目标 token |
| MLP | Multi-Layer Perceptron | 将本体或配对关系映射至 token |
| IK | Inverse Kinematics | 场景偏移后重求演示轨迹 |
| OOD | Out of Distribution | 未见外观、组合、类别或布局 |

## 为什么重要

仅给已经习惯预测视觉目标的策略增加深度/点图，不保证它会用几何。作者在 [DIAL](paper-dial-latent-world-vla.md) 变体上替换来自其他轨迹的特征，发现视觉目标改变影响远大于替换几何；任务空间的相对信息需要可读的接口及训练监督，而不是只增加输入维度。

| 项目 | 内容 |
|---|---|
| 机构 | 香港科技大学、小鹏机器人 |
| 版本 | [arXiv:2612.40603v1](https://arxiv.org/abs/2612.40603v1)，2026-12-24 |
| 本体 | 仿真 GR-1；真实 IRON 人形 |
| 发布状态 | [项目页](https://xpeng-robotics.github.io/gram/)、[README 仓库](https://github.com/zhongyingji/gram)，未发布可运行代码/权重/基准资产 |

## 核心原理与流程总览

1. 双目图经 FoundationStereo 估深度再反投影为相机坐标点图，右图输入 VLM，同时点图被独立编码。
2. 8 个 actor token 由本体状态（关节角及手位姿）投影作为 cross-attention query，提取手几何；8 个 target token 从指令和右图中的语义匹配读取目标几何。actor-target 的逐对差值、Hadamard 乘积拼接经 MLP 得 64 个关系 token。
3. 4 个 proposal query 汇聚关系 token，解码动作中间锚点；流匹配专家读观察、预测目标、actor、target、relation、proposal 全部 token 与本体状态生成动作块。
4. 辅助监督：贪心匹配左右手当前三维位置；抓取和释放事件前监督目标 token 与相对位移，事件后 mask；proposal 对真实动作块的均匀采样手位置监督。总损失为 0.5×动作流匹配 + 0.5×视觉目标损失 + 0.1×四个几何辅助损失之和。

```mermaid
flowchart TD
  ST["头部双目 RGB"] --> DP["FoundationStereo 深度和点图"]
  DP --> GE["几何编码"]
  ST --> IM["右图 + 指令"]
  IM --> VL["VLM 观察 / 视觉目标 / 目标 token"]
  PS["本体状态"] --> AC["Actor 查询"]
  GE --> AC
  GE --> TG["Target 查询"]
  VL --> TG
  AC --> RE["64 个手—目标关系 token"]
  TG --> RE
  RE --> PP["4 个 proposal token"]
  VL --> FM["Flow-matching action expert"]
  AC --> FM
  TG --> FM
  RE --> FM
  PP --> FM
  PS --> FM
  FM --> CH["动作块 -> 控制器"]
```

## 源码运行时序图

**不适用**：2026-12-31 仓库固定提交只包含 README；以上为论文数据流而非可执行入口。见[官方仓库核查](../../sources/repos/gram.md)。

## 工程实践

- 仿真基于 Qwen2.5-VL-3B、H=16、224×224，训练 80k 步 batch 256；VLM vision encoder 冻结，点图独立 trainable copy，4 次去噪执行 16 步。真机双目经 rectification，额外点图编码器 4 层 61M，588×336，H=50；两阶段 40k+40k 训练，proposal 监督动作索引 12/24/37/49。
- IRON 真机观测 54 维：双腕各 3D 位置+6D旋转(18)，头、腰各 6D旋转表示(12)，双手各 6 关节 sin/cos(24)。每步动作 42 维：双腕相对当前观测腕局部坐标共 18，头腰绝对命令旋转表示共 12，双手各 6 绝对命令共 12。输出合约含控制器转换，不是直接 42 电机力矩。
- RoboCasa-Geom-Train 按任务支持区间整桌平移、IK 重求、重放判成功，单轴训练但组合/相对测试新布局。候选 1656 经筛选为 1549，分为单轴 542、组合 719、关系 288；单轴表扩展包含额外 24 个 nominal case。单轴/组合以 scene validity+重放成功阈值 0.3；关系只核有效初始化，不保证每项运动可达。

## 实验与评测

| 对照 | 作者报告（论文表 1–3、A3） |
|---|---|
| 官方 RoboCasa GR1 Tabletop | GRAM 77.0%，DIAL 70.2%，FastWAM 73.3% |
| Geom 单轴 Z/Y/X | 71.1 / 65.3 / 61.3%，DIAL 58.0 / 65.3 / 59.9% |
| Geom 组合 Z×Y / Z×X / Y×X | 62.2 / 61.1 / 61.1%，DIAL 47.4 / 50.1 / 60.1% |
| Geom 关系 Y/X | 77.1 / 73.4%，DIAL 74.7 / 69.9% |
| 高度消融 | DIAL 31.0%，简单加几何 35.5%，目标 dropout 55.0%，GRAM 69.0% |
| IRON 真机约 60k 演示训练 | 绝对高度 33/50、关系高度 39/50；严格正确层 9/20，入架 11/20（表平均 50% 混合两指标） |
| H200 单调用延迟 | GRAM 316.4 ms / 16 步→19.8 ms/步；DIAL 139.6 ms / 16→8.7 ms/步；计本地序列化及处理、不计仿真 |

所有成绩为作者报告。官方基准及三种 OOD 仅训练原数据，任务各 50 次；Geom 混合训练，1549×10 回合。IRON 真机每设置 10 次，没有按测试条件微调。绝对高度 88–96 cm 仅 90 cm 训练见过，但原数据覆盖更高和更低高度，因此是内插而非外推。

## 与其他工作对比

- 官方 RoboCasa 桌面任务可直接读表 1 的 DIAL、FastWAM 与 GRAM。若关心空间泛化，另看 Geom 分轴结果。GRAM 在 Z 轴和两轴组合上的收益更明显，单轴 Y 与 DIAL 同为 65.3%。
- 在高度扰动消融中，仅给 DIAL 加入几何输入只带来小幅收益。读 GRAM 的增益时，应把几何输入、视觉目标 dropout 与动作提议的监督分别看。[DIAL](paper-dial-latent-world-vla.md)

## 结论

**显式几何关系及监督赋予几何真实影响动作的通路，但预测视觉目标仍有价值，不能认为点图取代 VLA/WAM。**

- 对空间外推应固定输入、训练量，检查替换几何/目标后动作及闭环成功是否变化。
- 几何 token、相对位移及动作锚点联合监督优于仅拼接深度；完整模型也未解决极端偏移。
- 54 维状态、42 维 action 与部署转换必须逐项核对，不能将 50 步 chunk 当 50 Hz。
- 316.4 ms/H=16 是摊销成本，需另验真机端到端观测年龄、控制节拍、延迟波动。

## 局限与风险

论文 §E 极端偏移低于 50%；Geom 为特定台面任务，过滤不可行条件后得分，不能声称通用空间泛化。OOD 未见物体类别 53.2% 低于 FastWAM 55.7%。真机仅一平台、三任务类别；真实传感质量、标定、遮挡和低层控制不保证几何输出可用。当前仓库无 LICENSE、公开实现/数据/权重未见。独立复现未执行。

## 关联页面

- [DIAL](paper-dial-latent-world-vla.md)：视觉目标路径基线。
- [立体匹配基础模型](../methods/stereo-matching-foundation-models.md)：双目深度与精度。
- [VLA](../methods/vla.md)：几何条件与空间泛化。
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [全文及附录归档](../../sources/papers/gram_arxiv_2612_40603.md)
- [项目页](../../sources/sites/gram.md)
- [仓库固定提交](../../sources/repos/gram.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.40603v1)
- [项目页真机与基准结果](https://xpeng-robotics.github.io/gram/)
