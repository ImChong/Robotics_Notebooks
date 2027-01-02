---
type: entity
tags: ["paper", "humanoid", "whole-body-control", "cross-embodiment", "hmi-papers"]
status: complete
updated: 2027-01-02
original:
  - ../../sources/papers/hmi_p037_xhugwbc-cross-humanoid.md
arxiv: "2602.05791"
venue: "HMI curated · 2026"
summary: "XHugWBC（HMI P037）：用物理一致的随机形态扩展训练分布，并以语义关节映射与本体图网络对齐异构人形，检验不更新权重的跨人形控制边界。"
related:
  - ../concepts/whole-body-control.md
  - ../queries/cross-embodiment-transfer-strategy.md
  - ./paper-notebook-h-zero-cross-humanoid-locomotion-pretraining-ena.md
  - ../tasks/humanoid-locomotion.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/hmi_p037_xhugwbc-cross-humanoid.md
  - ../../sources/repos/humanoid-motion-intelligence.md
authors:
  - "Yufei Xue"
  - "YunFeng Lin"
  - "Wentao Dong"
  - "Yang Tang"
  - "Jingbo Wang"
  - "Jiangmiao Pang"
  - "Ming Zhou"
  - "Minghuan Liu"
  - "Weinan Zhang"
institutions: [sjtu, shanghai-ai-lab]
---

# XHugWBC（HMI P037）

**XHugWBC**（*Scalable and General Whole-Body Control for Cross-Humanoid Locomotion*，2026，[arXiv:2602.05791](https://arxiv.org/abs/2602.05791)）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P037**，主分类为 **动作跟踪与全身控制**。本页为本库独立详情节点（编译自策展解读与公开元数据，非原文镜像）。

> 署名核对（2027-01-02）：[arXiv:2602.05791v3 作者元数据](https://arxiv.org/abs/2602.05791v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2602.05791v3) 中明确匹配的已注册机构：Shanghai Jiao Tong University、Shanghai AI Laboratory。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

用物理一致的随机形态扩展训练分布，并以语义关节映射与本体图网络对齐异构人形，检验不更新权重的跨人形控制边界。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 全身控制 |
| GNN | Graph Neural Network | 本体图网络对齐输入输出 |
| Sim2Real | Simulation to Real | 跨本体迁移相关 |
| DoF | Degrees of Freedom | 本体关节维度差异 |

## 为什么重要

- XHugWBC先从一套模板人形生成训练本体。形态随机化不会只改变腿长或躯干比例，而是同步调整几何、质量、惯量和关节参数，使每个虚拟机器人仍然对应物理一致的刚体系统。这样，策略训练时看到的不是一批外形不同但动力学相互矛盾的模型，而是覆盖肢段比例、质量分布和关节能力变化的本体族。跨本体策略能够适应新机器人，首先依赖这一训练分布提供足够的动力学变化。
- 在 HMI 六条技术路线中属于 **动作跟踪与全身控制**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P037 |
| 年份 | 2026 |
| 分组 | 动作跟踪与全身控制 |
| 开源状态 | 截至入库日未见稳定公开训练仓（以项目/论文页再核） |
| 原文 | https://arxiv.org/abs/2602.05791 |

## 核心原理

普通RL策略的观测和动作按某台机器人固定关节顺序展开，换本体后维度、语义和动力学都变了。XHugWBC从训练分布、表示和网络三处同时处理：生成物理一致的随机形态，把机器人关节映射到全局语义空间，再用显式建模形态结构的策略学习一个跨人形控制器。

### 流程直觉

```mermaid
flowchart LR
  A["问题 / 数据 / 观测"] --> B["XHugWBC"]
  B --> C["控制 / 策略 / 数据产物"]
  C --> D["评测或真机闭环"]
```

模块边界与符号定义以原文为准；上图只固定阅读骨架。

## 工程实践

不同机器人随后进入统一的32槽关节语义空间。每个髋、膝、腰、肩等关节按身体含义放到固定槽位，而不是沿用各自URDF中的名字和索引；目标机器人不存在或不可控的关节由可控性标记屏蔽。映射后的观测包含最近五步根角速度、投影重力、统一关节位置与速度和上一时刻动作，再拼接当前机器人可控制哪些关节以及全身运动命令。缺失关节使用mask而不是填成普通零值，是为了避免网络把“不存在的手腕自由度”误解为“存在但目标角度为零”。

| 检查项 | 建议 |
|--------|------|
| 一手来源 | 回 arXiv / DOI / 项目页核对数值与声明 |
| 开源边界 | 截至入库日未见稳定公开训练仓（以项目/论文页再核） |
| 本库定位 | 详情编译页；深入公式与实验表读原文 |

## 源码运行时序图

**不适用**（截至入库日未见稳定公开训练仓（以项目/论文页再核））。若后续官方发布可运行训练/推理入口，应补 `sources/repos/` 并更新本图。

## 实验与评测读法

- 把「仿真指标 / 真机证据 / 仅项目演示」分开记账。
- 对照同组相邻工作（见关联页面）时，对齐任务定义与观测接口，再比成功率。
- 综述类条目关注分类框架与缺口，不把引用列表当作选型排名。

## 结论

**XHugWBC 应作为 HMI「动作跟踪与全身控制」线上的独立知识节点阅读：先抓住其真正改变的问题接口，再决定是否进入复现或对比实验。**

- 核心贡献是问题表达或管线接口，而不只是单一网络结构名。
- 开源状态：截至入库日未见稳定公开训练仓（以项目/论文页再核）。
- 与本库已有相邻页交叉阅读，避免重复造页。
- 数值、消融与许可以一手来源为准；本页是编译索引。
- 若官方后续补齐代码/数据，应回写 `sources/` 与本节开源字段。

## 局限与风险

- 运动命令不仅包含根部前后、侧向和偏航速度，还包含身体高度、骨盆姿态、腰部偏航/俯仰/滚转以及步态相位与支撑设置。上肢干预标记允许外部遥操作器或上层控制器接管部分上肢命令，策略在观测中知道干预已经发生，从而让下肢针对手臂运动带来的质心和角动量变化进行补偿。若外部上肢动作在策略输入中完全不可见，下肢只能把它当作随机扰动，难以形成稳定的协同响应。
- 勿把 HMI 解读中的工程判断直接写成论文作者承诺。
- 经典控制论文与现代 RL/VLA 论文的「可复现」标准不同，选型时分开评估。

## 与其他工作对比

| 维度 | 本工作（XHugWBC） | [H-Zero 跨人形预训练](./paper-notebook-h-zero-cross-humanoid-locomotion-pretraining-ena.md) | [全身控制（概念）](../concepts/whole-body-control.md) |
|------|-------------------|--------------------------------------------------------------------------------------------|------------------------------------------------------|
| 方法族 | 形态随机化 + 语义关节映射 + 本体图网络的单控制器 | 跨人形运动预训练，为迁移到新本体提供先验 | 全身协调控制的通用问题设定 |
| 跨本体机制 | 物理一致随机形态 + 32 槽语义关节空间 + mask 屏蔽缺失关节 | 通过大规模预训练学习可迁移表示 | 不限定具体跨本体手段 |
| 关键假设 | 不更新权重即可覆盖异构人形；缺失关节用 mask 而非零填充 | 预训练分布需覆盖足够本体多样性 | 假设共享身体上多目标需联合协调 |
| 优化目标 | 检验零样本跨人形控制的边界 | 提供可复用的跨本体运动先验 | 定义协调与稳定的评价维度 |
| 关系/取舍 | 强调表示与网络对齐，换取无需重训的泛化 | 强调预训练规模，通常仍需下游微调 | 作为上位概念供两者定位 |

跨本体策略选型的整体视角见 [跨本体迁移策略](../queries/cross-embodiment-transfer-strategy.md)。

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [cross-embodiment-transfer-strategy](../queries/cross-embodiment-transfer-strategy.md)
- [paper-notebook-h-zero-cross-humanoid-locomotion-pretraining-ena](./paper-notebook-h-zero-cross-humanoid-locomotion-pretraining-ena.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)

- [人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：对照相关方法与适用场景。

## 参考来源

- [sources/papers/hmi_p037_xhugwbc-cross-humanoid.md](../../sources/papers/hmi_p037_xhugwbc-cross-humanoid.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [arXiv:2602.05791](https://arxiv.org/abs/2602.05791)
- [HMI 逐篇解读 P037](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P037.md)
