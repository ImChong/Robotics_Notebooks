---
type: entity
project_id: chemlab-assets
project: https://mbzuai-nlp.github.io/ChemLab-Assets/
code: https://github.com/mbzuai-nlp/ChemLab-Assets
tags: [repo, simulation, assets, manipulation, real2sim, mbzuai]
status: complete
updated: 2026-11-29
related:
  - ./nvidia-simready-central.md
  - ./visloc-rs.md
  - ../../roadmap/depth-real2sim.md
  - ../tasks/manipulation.md
  - ../methods/crisp-real2sim.md
  - ../methods/robot-model-description-workflow.md
sources:
  - ../../sources/sites/chemlab-assets.md
  - ../../sources/repos/chemlab-assets.md
  - ../../sources/datasets/chemlab-assets.md
original:
  - ../../sources/repos/chemlab-assets.md
  - ../../sources/datasets/chemlab-assets.md
summary: "为 203 台实验设备提供可动部件、机器可读行为契约和仿真运行时；可分别测试机器人面板操作、仪器行为与智能体的状态可见性。"
---

# ChemLab-Assets：可仿真实验设备资产 / Simulation-Ready Lab Instrument Assets

## 一句话定义

把有活动部件的三维设备模型、可执行行为和接口契约配成一套，让同一设备行为可用于三维机器人仿真和纯软件智能体评测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| URDF | Unified Robot Description Format | 描述连杆、关节限位与碰撞几何 |
| GLB | Binary glTF | 查看零件级可视几何，注意目录给出的上轴 |
| CLI | Command-Line Interface | 面向智能体的 `chemlab` 命令接口 |
| SI | International System of Units | 契约为状态和能力参数声明单位 |

## 为什么重要

门的几何可以做得很像，但打开门后，仪器读数稳定性是否改变，是另一层验收。这个项目把动作几何、可观察反馈、内部评测真值分开，便于判断失败来自机器人接触、仪器行为模型还是策略误读。

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 穆罕默德·本·扎耶德人工智能大学（MBZUAI） |
| 版本 | GitHub v1.5.0 和相应 Hugging Face 数据发布，2026-10-25 |
| 开放状态 | 代码 MIT；三维资产、契约和数据 CC BY-NC 4.0，第三方数据单独看 `NOTICE.md` |

## 核心原理与流程总览

1. **几何和接口分开。** GLB 用于浏览，URDF 附连杆、关节及碰撞代理，OBJ/Blender 提供零件资产；`asset.contract.json` 将部件、状态与能力绑定，并标注单位、校验与错误。目录坐标和目标查看器坐标需要分别核对。
2. **两条入口共享行为模型，不共享动作难度。** 三维场景中的机器人要实际做接触或触屏动作；CLI 惯用命令由适配器转换为模拟设备能力。CLI 的全局虚拟时钟由显式等待推进（包含带等待的复合命令），不是墙钟。文本命令成功不证明手爪、视角和接触处理成功。
3. **观测和评分真值分开。** 面板动作返回是否接受，屏显图像仍要识别；结构化屏幕页面状态可限定为评估器可见。任务检查器能查内部状态、调用日志或指定文件，避免只靠智能体自报通过。

```mermaid
flowchart LR
  A["厂商规格和公开资料"] --> B["GLB / URDF：零件与关节"]
  A --> C["设备契约：单位、可见性、能力"]
  B --> D["仿真器：接触和面板动作"]
  C --> E["设备行为运行时"]
  D --> E
  F["CLI：适配后调用模拟能力"] --> E
  E --> G["策略可观察：读数或屏显"]
  E --> H["评估器真值与检查器"]
```

## 源码运行时序图

下图来自 [OHAUS 天平行为核心](https://github.com/mbzuai-nlp/ChemLab-Assets/blob/abee1cc5c38ed856979e13736417e3bfbd124d17/scripts/balance_runtime.py)与[官方测试](https://github.com/mbzuai-nlp/ChemLab-Assets/blob/abee1cc5c38ed856979e13736417e3bfbd124d17/tests/test_balance_runtime.py)，只展示 PX224E 的合成载荷测试。调用者直接给定力值，不模拟机器人接触。

```mermaid
sequenceDiagram
  autonumber
  participant H as 官方单元测试
  participant B as Balance
  participant O as 状态断言
  H->>B: for_model 然后 press zero 上电
  H->>B: update 输入合成载荷和模型时间
  B->>B: 检查载荷变化和环境门控
  B-->>H: read 返回净重及稳定状态
  H->>B: update 保持载荷并模拟开门
  B->>B: 重置稳定计时
  B-->>H: 状态为 UNSTABLE，净重仍保留
  H->>O: 分别断言读数与状态
```

## 工程实践

- 固定 GitHub v1.5.0 与 Hugging Face 同版目录；两端目录哈希一致。导入时先核对关节限位、碰撞代理和局部坐标，再验证行为契约及可观察权限；`glb_up` 逐项记录为 186 台 Z-up、17 台 Y-up。
- 抽查 CHEM-001（METTLER TOLEDO XPR204E）URDF，找到 8 个移动、4 个转动和 20 个固定关节。目录的 12 个关节指活动关节，不能用 XML 元素总数代替。这个样例与上图的 OHAUS 行为单测是两台不同设备。
- 在固定源码上实际运行 `python tests/test_balance_runtime.py`，9 项全过，包括门开启使读数不稳定但不会清零、关门后需重新稳定。该用例不测试渲染、碰撞、CLI 隔离或真机计量精度。
- 对照 [NVIDIA SimReady Central](./nvidia-simready-central.md) 的多来源 OpenUSD 资产发现入口，ChemLab-Assets 的特色是专用设备的可执行接口与评分真值；对照 [CRISP Real2Sim](../methods/crisp-real2sim.md)，这里是预制的型号级资产，而不是从现场数据重建并校正接触一致性。

## 实验与评测

公开目录含 **203 台设备、16 域**，作者汇总为 **119 家厂商**；目录原始 `maker` 文本有 121 种，不能直接等同于厂商实体。106 台有可交互面板（58 触屏、28 文本菜单、20 参数轮询式面板）。作者报告 203 台转为 USD 在 Matterix 中运行，106 个面板做过仿真检查，其中 97 个面板接受过仿真机械臂按键或触屏；另提供 276 个自动检查任务。目录和这些作者演示是不同层级的证据，不是机器人真机完成率。

## 局限与风险

- 6,823 项声明能力中有 787 项标记不支持；区分能力未实现、调用被拒和评测失败。模型基于公开资料而非制造商 CAD，未用实体设备标定，也未发布配套 Matterix 机器人场景。此页仅归纳仿真资产及验证接口。
- 开放软件许可不覆盖所有资产用法：模型、契约、目录、数据适用非商业许可，第三方材料另看原条款。

## 结论

它提供可重复的软件行为模型和关节化设备，而不是经真机校准的数字孪生。

- 导入资产先验单位、坐标和活动关节，再验状态反馈与前置条件。
- 软件真值、仿真机器人接触和真实设备精度需分别验证。
- 训练或部署前按用途审查数据许可，不用源码 MIT 代替资产许可。

## 关联页面

- [机器人模型描述和资产接入](../methods/robot-model-description-workflow.md) · [机器人的操作任务](../tasks/manipulation.md)
- [NVIDIA SimReady Central](./nvidia-simready-central.md) · [CRISP Real2Sim](../methods/crisp-real2sim.md)
- [visloc-rs](./visloc-rs.md) · [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [GitHub 源码与运行核对](../../sources/repos/chemlab-assets.md)
- [项目官网归档](../../sources/sites/chemlab-assets.md)
- [Hugging Face 资产固定版核对](../../sources/datasets/chemlab-assets.md)

## 推荐继续阅读

- [官方项目页](https://mbzuai-nlp.github.io/ChemLab-Assets/) · [3D 浏览器](https://huggingface.co/spaces/MBZUAI/ChemLab-Assets-Explorer)
