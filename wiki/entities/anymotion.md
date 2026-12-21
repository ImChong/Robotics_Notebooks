---
type: entity
project_id: anymotion
code: https://github.com/fan-ziqi/anymotion
repository_owner: fan-ziqi
project: https://fan-ziqi.github.io/anymotion/
tags: [repo, trajectory-optimization, whole-body-control, mujoco]
status: complete
updated: 2026-12-21
summary: "AnyMotion 用声明式全身优化求参考轨迹，再用 BlinkMimic 2 训练闭环跟踪器；浏览器可运行导出策略。"
original: ../../sources/repos/anymotion.md
sources:
  - ../../sources/repos/anymotion.md
related:
  - ../methods/trajectory-optimization.md
  - ../methods/whole-body-motion-tracking.md
  - ./blinkmimic.md
---

# AnyMotion：跨本体全身轨迹优化与闭环跟踪 | AnyMotion: Declarative Whole-Body Trajectory Optimization and Tracking

## 一句话定义

AnyMotion 将动作写成机器人模型、接触阶段和目标的声明，统一求解参考轨迹，再训练跟踪器在仿真中执行。

## 英文缩写速查

| 缩写 | 全称 | 作用 |
|---|---|---|
| TO | Trajectory Optimization | 离线求解全身参考轨迹 |
| BPTT | Backpropagation Through Time | 利用可微世界模型训练跟踪策略 |
| SDF | Signed Distance Field | 声明器械或地形间隙约束 |
| WASM | WebAssembly | 在浏览器内运行 MuJoCo |

## 为什么重要

不同体型的动作可以复用同一个求解器和代价配置，但仍需各机体的模型、关节与电机限制。与手调每个动作的独立优化程序相比，改动主要集中在任务声明，求出的轨迹仍要过物理审计和闭环验证。

## 核心机制

```mermaid
flowchart LR
    A["MJCF 与机器人限位"] --> C["AnyTO 统一编译"]
    B["MotionSpec：目标、接触相、间隙"] --> C
    C --> D["CasADi 转录，IPOPT 离线求解"]
    D --> E["参考轨迹与质量审计"]
    E --> F["BlinkMimic 2 世界模型 BPTT"]
    F --> G["导出 ONNX，进行 CPU MuJoCo 闭环审计"]
    G --> H["浏览器运行已导出的策略"]
```

- **AnyTO** 是独立符号优化引擎。Froude 无量纲缩放用机体质量、参考高度和重力统一代价口径。零手写约束指 504 项任务没有自定义约束回调，并非没有约束；接触时序仍由语法生成或由任务声明，动力学、限位和碰撞距离由编译器转录。
- **AnyFlip** 用起始姿态、空翻动作、结束姿态组成动作库，训练时每种机器人一套跟踪策略，并非一套权重跨八种机器人。
- **AnyTask** 有 6 个跑酷、6 个器械和 3 个多体任务，最大为 58 自由度；同样用 AnyTO，但跟踪需处理场景及多体耦合。

## 实验与评测

| 范围 | 作者报告的离线结果 | 作者报告的闭环结果 |
|---|---|---|
| AnyFlip（8 种机器人，489 项） | 489/489 求解成功，468/489 通过严格轨迹质量门槛 | GPU 481/489、CPU FP32 ONNX 480/489 严格通过 |
| AnyTask（15 项） | 13 项求解成功，2 项达到求解器可接受水平 | GPU 14/15、CPU FP32 ONNX 13/15 严格通过 |

通过数来自仓库规定的测试协议，不是这次入库实测；闭环测试也不等于真机成功率。

## 工程实践

官方入口把优化、导出、训练及生成网页资产分开。浏览器的 **Reference** 是参考回放，**Live Policy** 才是带物理反馈的策略执行。论文附录明确区分离线 CPU 审计用的 FP32 模型，与浏览器 AnyFlip 展示的 INT8 权重量化版本。

### 源码运行时序（静态核对）

依据固定版本的 [AnyFlip CLI](https://github.com/fan-ziqi/anymotion/blob/5c5a24ddf89998cc13be3d249146c6f9efbb98b3/scripts/anyflip.sh)、[统一编译器](https://github.com/fan-ziqi/anymotion/blob/5c5a24ddf89998cc13be3d249146c6f9efbb98b3/anyto/unified/compiler.py) 与 [浏览器执行入口](https://github.com/fan-ziqi/anymotion/blob/5c5a24ddf89998cc13be3d249146c6f9efbb98b3/web/src/live.js)。

```mermaid
sequenceDiagram
    participant C as AnyFlip CLI
    participant T as AnyTO
    participant M as BlinkMimic 2
    participant B as Browser
    C->>T: 从动作语法生成声明并请求求解
    T-->>C: 返回轨迹及审计输入
    C->>M: 导出参考并训练跟踪策略
    M-->>C: 保存检查点供 ONNX 导出
    C-->>B: 发布模型与场景资产
    loop Live Policy
        B->>B: 读取仿真状态，执行策略并推进 MuJoCo
    end
```

## 局限

复杂多体问题仍可能离线求解数分钟到数小时。稀疏配置下部分轨迹在求解节点之间出现碰撞穿透或短时超扭矩；隐式抓持没有物理脱扣力上限。作者把实机部署列为后续工作，不可用仿真通过替代真机验收。

## 关联

- [轨迹优化](../methods/trajectory-optimization.md)：统一声明编译与离线求解。
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：执行离线参考与抵抗扰动是独立环节。
- [BlinkMimic](./blinkmimic.md)：上游技术谱系；AnyMotion 是不同的系统项目。

## 参考来源

- [作者 README 链出的发布版论文 PDF](https://github.com/fan-ziqi/anymotion/releases/latest/download/paper.pdf)：归档中的通读对象为固定提交的 TeX 正文与附录，并非本次另行下载的 PDF；公开 arXiv ID 未确认。


- [固定版本来源归档](../../sources/repos/anymotion.md)
- [项目页与浏览器演示](https://fan-ziqi.github.io/anymotion/)
- [作者手稿正文与附录](https://github.com/fan-ziqi/anymotion/blob/5c5a24ddf89998cc13be3d249146c6f9efbb98b3/paper/main.tex)

## 继续阅读

- [AnyTO、AnyFlip 与 AnyTask 官方入口](https://github.com/fan-ziqi/anymotion)
