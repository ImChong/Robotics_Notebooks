---
type: entity
project_id: simsure
arxiv: "2612.04156"
project: https://sjauhri.github.io/simsure/
code: https://github.com/sjauhri/simsure
status: complete
updated: 2026-12-04
tags: [paper, simulation, physical-ai, articulated-objects, real2sim, mujoco]
summary: "通过接触物理和行为门槛检验并修复刚体、铰接 3D 资产，并用交互描述辅助任务与训练数据生成。"
original:
  - ../../sources/papers/simsure_arxiv_2612_04156.md
sources:
  - ../../sources/papers/simsure_arxiv_2612_04156.md
  - ../../sources/repos/simsure.md
  - ../../sources/datasets/simsure-100k.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-simulation-integration.md
  - ../tasks/manipulation.md
---

# SimSure：面向交互式 3D 资产的行为验证 | SimSure: Towards Behavior Guarantees for Interactive 3D Assets

## 一句话定义

SimSure 用实际物理交互定义资产是否仿真就绪：能导入只是第一步，还要在适用条件下站稳、保持关节闭合，并以合理的力打开而不卡死。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MJCF | MuJoCo XML Format | 含碰撞体与物理属性的 MuJoCo 模型 |
| USD | Universal Scene Description | Newton 路径的场景资产格式 |
| URDF | Unified Robot Description Format | 部分发布资产也提供该格式 |
| VLM | Vision-Language Model | 帮助分类和提出候选关节，不替代仿真验收 |

## 为什么重要

纹理很像真实的柜子，门也可能因为碰撞体填满柜内空间而拉不开，或者地面支撑、质量分布不合理而倾倒。把「打开且未倾倒」变成可复验的行为门槛，比只看文件能否导入或动画是否像真的更接近机器人的训练需求。

## 核心机制与流程

区分刚体与铰接资产，再按站立、未指定姿态、固定安装三类选测试；不适用不计作通过。静态几何、质量与关节检查通过后，再核对受力、接触与可动部件行为。失败按诊断修碰撞体、质量、静置姿态、关节方向/限位或摩擦再测；无法修复的关节可能焊死，不能把通过等同为保留了原有全部自由度。

```mermaid
flowchart LR
    A["来源网格和物性"] --> B["刚体或铰接及安装类别"]
    B --> C["静态检查与动态行为测试"]
    C --> D{"满足相应规范"}
    D -->|否| E["按失败原因修复并复测"]
    E --> C
    D -->|是| F["整理物性与交互描述"]
    F --> G["按机器人负载、开门力、可达性选样"]
```

## 源码运行时序图

对齐 [`sjauhri/simsure`](https://github.com/sjauhri/simsure)（`1f256994`）中 `simsure verify` / `cmd_verify` / `gate_mjcf` / `criteria.judge_object` 执行链路：

```mermaid
sequenceDiagram
    participant U as simsure verify
    participant C as cmd_verify
    participant M as gate_mjcf
    participant D as MuJoCo 测试
    participant K as criteria.judge_object
    U->>C: 输入模型和输出目录
    C->>M: 规整模型并初始化记录
    M->>D: 跑静态及适用的动态测试
    D-->>M: 返回行为测量与错误记录
    M->>K: 按类别整合判定
    K-->>C: 记录 JSON 并返回状态码
```

Newton 是另一条入口：本地转换 USD 后由 Newton 导入执行同类测试，共用判定规则；不要用 MJCF 的通过日志冒充 Newton 的通过日志。

## 实验与评测

| 证据 | 作者报告 | 口径 |
|---|---|---|
| 资产行为 | 36% → 80%；铰接 7.5% → 74% | 145,316 个来源资产；对照已补基础碰撞体和质量，80% 为去重前 |
| 去重与双引擎 | 104,904 件、26,076 件可动；97% | 后一数字是 MuJoCo 通过的修复资产在 Newton 也通过的比例，发布用 MuJoCo 判定 |
| 单图生成 | 117/850 份达验证标准，对照 PhysX-Omni 50/850 | 预测关节、碰撞体、质量和材质；不是任意单图的交付保证 |
| 策略训练 | 45%、18%、11% | 同资产库按类别选取对照为 23%、9%、4%；分别为桌面抓放、桌面开门、移动开门的仿真成功率 |

## 对比

作者在 200 件人工标注资产上报告 SimSure 通过判定的精确率为 88%；同协议中的 SimReady 和 PhysX-Bench 为 48–51%。区别在于有接触与重力时的开合、倾倒等测试，而不只问关节是否曾移动。这是该抽样评估，不表示所有来源都达到 88%。

## 工程实践

- 先按索引筛许可、质量、关节类型、可用抓取及开门力；将已验证物性与另行恢复的视觉材质分开验收。
- 解析公开索引实得 85,879 件（19,585 件可动）；另有需接受条款的发布，不等于论文规模全部免申请。直接下发包给 MuJoCo；Newton 需要另行转换 USD 并单独执行测试。锁定引擎版本、资产版本和验收类别。
- 本地用 MuJoCo 3.5.0 在 CPU 运行官方单柜样例，判为 Articulated-Standing 的 verified；没有跑 Newton 或批量验证。
- 复验时既记录通过，也记录测试不适用、缺信息、修复后焊接关节和测量边界。交互描述里的抓取、关节力及把手参数应根据机器人和任务重新筛选。

## 局限与风险

行为通过只对规定的类别、门槛和测试条件成立，不覆盖任意外力、接触模型、软体或实机部署。论文单图结果仍有大量样本不过关。资产逐件沿用原许可，源纹理与网格的访问条件另外核对；仓库 MIT 并不覆盖全部数据。

## 结论

可以把 SimSure 用作仿真资产的验收与修复环节，但不能用导入成功、通过单项行为测试或数据集的名义规模替代实际任务验证。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [仿真集成](../methods/robot-simulation-integration.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文与附录归档](../../sources/papers/simsure_arxiv_2612_04156.md)
- [源码与验证入口](../../sources/repos/simsure.md)
- [数据发布记录](../../sources/datasets/simsure-100k.md)

## 推荐继续阅读

- [项目主页](https://sjauhri.github.io/simsure/) · [官方数据合集](https://huggingface.co/collections/3dailab/simsure)
