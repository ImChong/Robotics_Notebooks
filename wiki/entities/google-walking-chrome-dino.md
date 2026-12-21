---
type: entity
project_id: google-walking-chrome-dino
project: https://www.youtube.com/watch?v=i9DWEDar2ok
tags: [google-deepmind, robotics, mujoco, sim2real, rapid-prototyping]
status: complete
updated: 2026-12-21
summary: "Google 用 Gemini Helium 与 Antigravity 辅助开发可步行的 3D 打印恐龙，MuJoCo 训练步态并部署到树莓派，实机装配及复测由团队完成。"
original:
  - ../../sources/blogs/google-antigravity-walking-chrome-dino.md
sources:
  - ../../sources/blogs/google-antigravity-walking-chrome-dino.md
related:
  - ./google-deepmind-robotics-antigravity-plugin.md
  - ./mujoco-playground.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/sim2real-transfer-workflow.md
---

# Walking Chrome Dino：用 Gemini 辅助开发会走路的恐龙 | Walking Chrome Dino with Gemini Helium and Antigravity

## 一句话定义

一个从工程设计、打印装配、仿真步态训练到树莓派部署的周末原型；Gemini Helium 帮助开发，步态由单独训练的控制策略执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CAD | Computer-Aided Design | 设计外壳及机械装配 |
| RL | Reinforcement Learning | 在 MuJoCo 中训练步态策略 |
| SysID | System Identification | 根据实物响应校准动力学 |
| BOM | Bill of Materials | 可复现装配所需物料表，本案例未公开 |

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 机构 | 谷歌 DeepMind（Google DeepMind）与 Google Antigravity |
| 资料 | 2026-12-18 官方博客第 5 节与 119 秒官方演示 |
| 成果 | 3D 打印的可步行恐龙原型，以及独立 SO-101 机械臂戴帽演示 |

## 为什么重要

录像最值得看的不是最后走起来的镜头，而是两个暴露问题的迭代：USB-C 接头与打印件干涉，靠实物照片反馈修改；首次步行没达到预期，回仿真再训练。这两次返工说明仅生成 CAD 或成功训练并不足以通过 [Sim2Real 验收](../methods/sim2real-transfer-workflow.md)。

## 核心机制

```mermaid
flowchart LR
  A["人提出造一只会走路的恐龙"] --> B["Gemini 辅助 CAD 和电子规划"]
  B --> C["人工打印、接线和组装"]
  C -->|"USB-C 干涉：照片反馈"| B
  B --> D["构建 MuJoCo 场景并训练步态"]
  C --> E["标定与系统辨识"]
  D --> F["树莓派部署训练后的策略"]
  E --> F
  F --> G["桌面步行试验"]
  G -->|"首跑未达预期"| D
  G -->|"实机演示"| H["原型步行；独立 SO-101 戴帽"]
```

## 源码运行时序图

**不适用**：未找到这个原型的专用仿真环境、训练入口、权重与树莓派控制源码；通用技能源码不能充当恐龙控制实现。

## 工程实践

- 演示中，组装阶段发现 USB-C 接头装不进打印件；团队将照片反馈给 Gemini 修改设计，人工加装抓地脚垫。随后设置树莓派、标定和辨识，在首跑不理想后重新调整 MuJoCo 并训练。资料没披露所拟合参数、传感器字段、控制频率或门槛，不能据此反推。
- 如从自己的原型起步，可以用[仿真场景构建](../methods/robot-simulation-scene-generation.md)分开核对外观、碰撞体和物理参数，再验证装配、标定及安全控制。开源的 [MuJoCo Playground](./mujoco-playground.md) YAM 系统辨识是可检查的关节拟合示例，不是恐龙所用的已证实实现。
- [Antigravity 机器人插件](./google-deepmind-robotics-antigravity-plugin.md) 公开技能和辅助代码；需用其中的通用流程自行补齐机器人数据和验证。

## 局限与风险

“一个周末”是团队对单一成功原型的描述，有人工装配、排障和复测，不等于自动完工。官方未给出多次步行成功率、续航、速度或复现包；也未展示 Gemini 坐在控制回路中直接发步态动作。SO-101 是另一台机械臂，不能据其戴帽直接判断恐龙支持自主物体操作。未执行代码或真机验证。

## 关联页面

- [Robotics Antigravity 插件](./google-deepmind-robotics-antigravity-plugin.md)
- [MuJoCo Playground](./mujoco-playground.md)
- [机器人仿真场景构建](../methods/robot-simulation-scene-generation.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [官方文章、作者帖与演示核对记录](../../sources/blogs/google-antigravity-walking-chrome-dino.md)

## 推荐继续阅读

读 [Google 官方文章](https://developers.googleblog.com/go-agentic-across-robotics-domains-with-gemini-helium-and-google-antigravity/)第 5 节；看[官方演示](https://www.youtube.com/watch?v=i9DWEDar2ok) 0:48–1:27 的装配和首次步行返工。通用可复现实验另见 [Playground 系统辨识说明](https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/docs/sysid.rst)。
