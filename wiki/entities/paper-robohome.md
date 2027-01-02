---
type: entity
project_id: robohome
arxiv: "2611.37700"
project: https://roboparty.github.io/RoboHome/
code: https://github.com/Roboparty/RoboHome
status: complete
updated: 2027-01-02
tags: [paper, roboparty, scene-generation, simulation, loco-manipulation, datasets]
summary: "RoboHome 用可通行、可交互约束由真实户型生成全屋，并用视频参考、仿真真值和可回滚专家程序生成长程移动操作数据。"
original:
  - ../../sources/papers/robohome_arxiv_2611_37700.md
sources:
  - ../../sources/papers/robohome_arxiv_2611_37700.md
  - ../../sources/repos/roboparty-robohome.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../tasks/loco-manipulation.md
  - ./party-os.md
authors:
  - "Haifeng Zhang"
  - "Yuchen Wang"
  - "Yuchen Bian"
  - "Ningze Qi"
  - "Shengze Xu"
  - "Qizhao Geng"
  - "Haoyang Luo"
  - "Hanbing Zhang"
  - "Qimai Yan"
  - "Zhexiong Wang"
  - "Zengxiang Huang"
  - "Rui Song"
  - "Jianjie Chen"
  - "Guangxin Yang"
  - "Junhan Sun"
  - "Qiaozhi Wang"
---
# RoboHome：面向长程移动操作的全屋仿真与数据生成 / Whole-Home Simulation Scene and Data Generation for Embodied Long-Horizon Loco-Manipulation

> 署名核对（2027-01-02）：[arXiv:2611.37700v1 作者元数据](https://arxiv.org/abs/2611.37700v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

RoboHome 先把真实户型布置成能走、能开门与拉抽屉的互动房屋，再以生成视频定动作形态、仿真真值定落点，产生经回滚与重放验证的多本体移动操作轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLM | Vision-Language Model | 本地解析户型图的模型 |
| ACT | Action Chunking with Transformers | 用生成数据微调的策略之一 |
| USD | Universal Scene Description | 公开代码支持的场景交换表示 |
| SR | Success Rate | 场景保存后同时通过验证的比例 |

## 为什么重要

照片般的屋子不一定能做任务。房间连通、门可打开、抽屉前能站、物体有稳定支撑，是彼此不同的验收条件。[机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)和[移动操作](../tasks/loco-manipulation.md)应分别考察环境可用性和策略完成率。

## 核心原理

1. **户型约束布局。** 从真实平面图选建筑壳体，先放代表房间用途与相互关系的语义包络；随后在原始尺度下联合选家具、位置与朝向，检查边界、碰撞、支撑、入口连通及门和抽屉的活动空间。
2. **生成视频作参考。** 编码智能体写目标谓词与视频提示。动作恢复和重定向后按移动与操作分段；移动保留平面路线，操作保留相对末端路径和手部开合时序。专家程序再用仿真真值确定目标位置，而不是直接执行视频中的绝对坐标。
3. **从重试中筛数据。** 冻结跟踪器执行全身参考；检测到落点误差或阶段失败时回滚并调整。批采修改起始条件，确定性重放通过检查才保存。G1 标签是 50 Hz、40 维的参考指令，不是低层关节力矩。

```mermaid
flowchart LR
  A["真实平面图"] --> B["语义包络预排"]
  B --> C["联合检索资产与位姿"]
  C --> D["验证通行与互动空间"]
  D --> E["全屋场景"]
  E --> F["任务谓词和生成视频"]
  F --> G["动作重定向与专家程序"]
  G --> H["仿真真值定位与跟踪"]
  H -->|误差或失败| G
  H --> I["固定初始状态重放与验收"]
```

## 工程实践

- 先验证房间可达，再验证从机器人真实站姿到家具交互区的可达性。论文 0.175 m 探针的连通性阈值低于三台机器人的站立占地，不保证每个本体真正可走。
- 公开软件的可核验流程只到场景。入口 `scene_workflow.py` 运行 `src/scene_workflow.py`，后者分发建筑壳体、任务场景流水线与渲染进程。核对 `execution_summary.json` 的退出码、最终产物和警告；机器人任务说明文件并非真实执行记录。
- [Party OS](./party-os.md) 把 RoboHome 列为 Infra 数据生成项目，[RoboParty Lab](https://lab.roboparty.com/) 是研发门户。两者不是论文代码的替代入口。

## 源码运行时序图

对齐 [`Roboparty/RoboHome`](https://github.com/Roboparty/RoboHome)（`890816a0`）中 `scene_workflow.py` 调度链路：

```mermaid
sequenceDiagram
  participant U as 调用者
  participant C as 场景 CLI
  participant P as 场景子进程
  participant F as Case 产物
  U->>C: build-shell
  C->>P: build_native_shell_case.py
  P->>F: 持久化壳体
  U->>C: prepare、execute、audit
  C->>P: task_scene_pipeline.py 分发各阶段
  P->>F: 保存场景、任务说明与审计摘要
  U->>C: render
  C->>P: render_case.py
  P->>F: 渲染图
```

## 评测与证据

| 设置 | 作者报告 | 读法 |
|---|---|---|
| 表 3：20 户型、每个三种子 | 55/60；Holodeck 38/60、EmbodiedGen V2 29/60；碰撞物体 0.2% | 质量统计针对成功生成的场景；各基线用原生资产池与其接口接受的输入 |
| 表 3：可达性 | 房间 97.7%，操作区 73.2% | 房间有通路，不代表可到达操作位置 |
| 附录表 S3：产物规模 | 20K+ 场景、60K+ 轨迹约 750 小时；资产来源 120K+，运行合格 19,795 | 论文规模，不等于公开下载规模 |
| 表 6：G1 六个仿真任务 | 轨迹接受率平均 87.3%；搬箱接受率 86%，最优策略仅 35% | 每任务 50 条轨迹微调、20 次闭环测试；轨迹通过率不是策略成功率 |
| 表 6：成本 | 约 70 美元/小时轨迹数据 | 是 300 条样本摊销的专家程序编写 API 费，不含视频、场景生成或仿真 |

## 方法对比

- 与只检查边界和碰撞的布局搜索相比，完整方法消融中的保存率同为 95%，但同时通过验证的比例为 95% 对 25%（表 5，同一组 20 次尝试）。这区分了有产物与产物可用。
- 与按示范直接重放不同，视频提供相对路径，仿真真值给出操作目标，失败阶段可恢复状态重试；论文未报告该机制单独在真机上的增益。

## 局限与风险

- 主要是单层住宅，资产和渲染质量有限；几何交互估算仍需真实轨迹检查。定量运行只针对一个模拟器内的 G1，RP1 和 Luna 不具备相同评测证据。
- 不含人类示范不等于没有预训练、专家资产标注、仿真真值、API 成本或预训练跟踪器。
- Apache-2.0 覆盖开源代码，不涵盖所有第三方资产与数据。未运行完整仿真、训练或真机。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [移动操作任务](../tasks/loco-manipulation.md)
- [Party OS](./party-os.md) · [RoboParty Lab 技术地图](../overview/roboparty-lab-party-os-technology-map.md)

## 结论

RoboHome 的实用价值是把全屋场景的可用性和轨迹的可重放性拆成可验收步骤。当前最直接可读的复现入口是场景工具，不是完整的专家轨迹及训练栈。

## 参考来源

- [原文核对](../../sources/papers/robohome_arxiv_2611_37700.md)
- [官方发布与源码核对](../../sources/repos/roboparty-robohome.md)

## 推荐继续阅读

- [论文 v1 PDF：附录 A–B 的场景和专家轨迹](https://arxiv.org/pdf/2611.37700v1)
- [官方项目与场景演示](https://roboparty.github.io/RoboHome/)
