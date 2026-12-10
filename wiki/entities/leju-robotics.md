---
type: entity
tags: [humanoid, hardware, open-source, leju, kuavo, dataset-ecosystem]
status: complete
updated: 2026-12-10
related:
  - ./humanoid-robot.md
  - ./openlet.md
  - ./letools.md
  - ./let-base-dataset.md
  - ./icra-2026-real-i.md
  - ./lerobot.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ./paper-motion-cerebellum-guidewalk.md
  - ./unitree.md
sources:
  - ../../sources/sites/lejurobot.md
  - ../../sources/sites/openlet-openatom.md
  - ../../sources/sites/letools-lejurobot.md
original:
  - ../../sources/sites/lejurobot.md
  - ../../sources/sites/openlet-openatom.md
summary: "乐聚机器人：KUAVO（夸父）全尺寸人形与轮臂双形态产品线，覆盖科研开箱、商服导览、工业分拣与训练场数据生态；牵头运营 OpenLET 开源真机数据集社区。"
---

# 乐聚机器人（Leju Robotics）

**乐聚机器人**（[lejurobot.com](https://www.lejurobot.com/zh)）是国内 **全尺寸人形机器人产业化** 代表厂商之一：以 **KUAVO（夸父）** 系列人形与 **OpenLET** 数据社区，把「能买到的整机 + 能下载的真机小时 + LeRobot 复现教程」串成一条 **科研—工业—数据** 闭环。

## 一句话定义

**全尺寸人形硬件平台商 + 真机数据生态运营方：KUAVO 负责机体与场景落地，OpenLET 负责把采集数据与挑战赛资源开源给 VLA/IL 社区，[LeTools](./letools.md) 负责官方训练胶水与原子技能编排。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KUAVO | — | 乐聚通用人形机器人产品系列（含 4 Pro、5、5-W 等） |
| VR | Virtual Reality | OpenLET 采集使用的沉浸式遥操界面 |
| IL | Imitation Learning | 模仿学习；OpenLET 提供 Kuavo + LeRobot 范例 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略；LET 数据可作后训练语料 |
| CRAIC | China Robot and AI Competition | 社区栏目之一的人形机器人挑战赛 |
| REAL-I | — | ICRA 背书的具身智能工业任务挑战赛系列 |

## 为什么重要

- **全尺寸 + 开箱科研叙事：** 与教育级小型人形不同，KUAVO 强调 **科研平台开箱即用** 与 **工业/商服场景方案**，适合作为 **loco-manipulation 真机** 对照 [Unitree](./unitree.md) 的国产全尺寸选项。
- **数据不只是宣传：** [OpenLET](./openlet.md) 在开放原子社区发布 **>60,000 分钟** LET 系列真机数据，并配套 **AtomGit 仓库 + LeRobot 转换/部署**——降低「有整机但缺可训练数据」的摩擦。
- **学术—产业交叉：** 与哈工大等联合的人形运动控制论文（如 [GuideWalk](./paper-motion-cerebellum-guidewalk.md)）说明其在 **运动控制研究圈** 亦有持续曝光。

## 核心原理与产品方案（策展）

| 层级 | 代表 | 要点 |
|------|------|------|
| **硬件** | KUAVO 4 Pro、KUAVO 5 / 5-W | 全尺寸人形；5 系强调 **轮臂双形态** 与工业场景升级 |
| **公开案例** | 夸父火炬手、亚冬会传递等 | 运动控制与大活动部署的品牌展示（非学术 benchmark） |
| **场景包** | 科研 / 商服 / 工业 / 训练场 | 从实验室到展厅导览、汽车 3C 分拣、数据训练场 |
| **数据生态** | [OpenLET](./openlet.md) | LET 全身运控、灵巧手、轮臂基础操作 + 挑战赛；**模态**含 VR 遥操 RGB 视觉、全身动捕重定向与力触觉灵巧手数据 |
| **软件层** | [LeTools](./letools.md) | Learning（rosbag→LeRobot v3→ACT/π/GR00T/LingbotVLA）+ Skills（SkillBase 行为树）；门户 <https://www.letools.lejurobot.com/> |

## 工程实践与开源入口

| 类型 | 入口 | 说明 |
|------|------|------|
| 数据集社区 | [openlet.openatom.tech](https://openlet.openatom.tech/) | 社区首页、专栏与仓库聚合 |
| 旗舰数据仓 | [LET-Base-Dataset](https://atomgit.com/OpenLET/LET-Base-Dataset) | 轮臂基础操作（Kuavo 4 Pro / 5W） |
| IL 工具链 | [kuavo-manip-open](https://atomgit.com/OpenLET/kuavo-manip-open) | rosbag→parquet、训练、仿真与真机部署 |
| 官方训练/技能栈 | [LeTools](./letools.md) | [LeTools-Learning](https://github.com/LejuRobotics/LeTools-Learning)（GPL-3.0）+ [letools_opensource](https://github.com/LejuRobotics/letools_opensource) |
| HF 旗舰数据 | [LET-Base-Dataset](./let-base-dataset.md) | Kuavo 真机操作 rosbag；CC-BY-NC-SA-4.0 |
| ICRA 赛事包 | [REAL-I](./icra-2026-real-i.md) | 仿真三任务各约 1000 bag；真机 split 待更新 |
| 整机官网 | [lejurobot.com/zh](https://www.lejurobot.com/zh) | 产品参数与方案咨询（**非** 整机 CAD 全开源） |

> **开源边界：** OpenLET 侧 **数据与教程已开源**；KUAVO 整机为 **商业产品**，不等同于 [灵犀 X1](./agibot-lingxi-x1.md) 类「硬件图纸全开放」路线。

## 机制与架构图

```mermaid
flowchart LR
    HW["KUAVO 整机硬件 (4 Pro / 5 / 5-W 轮臂双形态)"] --> Cap["多模态数据采集 (VR 遥操 RGB / 全身动捕 / 力触觉灵巧手)"]
    Cap --> OpenLET["OpenLET 开源社区 (LET 系列数据集 / AtomGit / REAL-I 赛事)"]
    OpenLET --> LeToolsL["LeTools-Learning (rosbag -> LeRobot v3 -> ACT / pi / GR00T / LingbotVLA)"]
    LeToolsL --> LeToolsS["LeTools Skills (SkillBase 行为树原子技能编排)"]
    LeToolsS --> Deploy["场景落地 (科研开箱 / 商服导览 / 工业分拣 / 训练场)"]
```

## 源码运行时序图

乐聚在软件开源层提供的核心训练与部署实现位于 `LejuRobotics/LeTools-Learning`（`main` 分支）。主链路依次经过 `kuavo_data/CvtRosbag2Lerobot.py`（rosbag 转 LeRobot Dataset v3）、`kuavo_model/train.py`（合并 `total/` 与简版 YAML 后调起单卡或 `accelerate` 训练）以及 `kuavo_deploy/eval.py`（按配置分发至通用交互控制器 `kuavo_deploy/src/scripts/script.py` 或 Roban 全身部署 `roban_wholebody_deploy/runner.py`；外部 VLA 策略可通过 ZeroMQ 推理服务 `kuavo_deploy/kuavo_service/server.py` 或 `kuavo_server/serve.py` 接入）。

```mermaid
sequenceDiagram
  autonumber
  actor User as 开发者
  participant Cvt as kuavo_data/CvtRosbag2Lerobot.py
  participant Train as kuavo_model/train.py
  participant Eval as kuavo_deploy/eval.py
  participant Script as src/scripts/script.py 或 runner.py
  participant Srv as kuavo_service/server.py
  participant Env as KuavoSimEnv 或 KuavoRealEnv

  User->>Cvt: 配置 KuavoRosbag2Lerobot.yaml 并执行转换
  Cvt-->>User: 生成 LeRobot Dataset v3 目录
  User->>Train: 指定 --policy 与 --launcher python 或 accelerate
  Train->>Train: 合并 total 与覆盖 YAML 并写入临时 JSON 配置
  Train-->>User: 输出策略 checkpoint
  User->>Eval: 传入 configs/deploy/deploy.yaml
  Eval->>Script: 按 is_roban_config 分发执行子进程并绑定 SIGUSR1/2
  opt 外部 VLA client 模式
    User->>Srv: 启动 BaseInferenceServer 监听 ZeroMQ REP
    Script->>Srv: TorchSerializer 发送观测并取回 action
  end
  Script->>Env: 经 ROS 或 CycloneDDS 下发关节与末端指令闭环评测
```

- **最短复现路径：** `python kuavo_data/CvtRosbag2Lerobot.py` → `python kuavo_model/train.py --policy act` → `python kuavo_deploy/eval.py configs/deploy/deploy.yaml`。
- **已核查仓库文件（`LejuRobotics/LeTools-Learning` @ `main`）：** `README.md`、`kuavo_data/CvtRosbag2Lerobot.py`、`kuavo_model/train.py`、`kuavo_deploy/eval.py`、`kuavo_deploy/src/scripts/script.py`、`kuavo_deploy/kuavo_service/server.py`、`kuavo_deploy/roban_wholebody_deploy/runner.py`、`kuavo_server/serve.py`。

## 常见误区或局限

- **误区：乐聚 = 只有整机没有数据。** 运营方身份包含 **OpenLET 数据枢纽**；研究选型应同时看 [OpenLET](./openlet.md) 子集与采集协议。
- **误区：LET 数据可零样本跨到任意人形。** 数据来自 **Kuavo  kinematics / 传感器布局**；迁移到 G1/H1 等仍需重定向或再采集。
- **局限：** 相对 Unitree，国际论文 benchmark 中的 **出现频率仍较低**；社区影响力依赖 OpenLET 持续更新与赛事牵引。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md) — 从轮臂平台的移动与操作分工理解落地场景。
- [OpenLET](./openlet.md) — LET 数据集与 AtomGit 仓库
- [LeTools](./letools.md) — 官方 Learning / Skills 软件层
- [LET-Base-Dataset](./let-base-dataset.md) — HF 真机操作集
- [ICRA 2026 REAL-I](./icra-2026-real-i.md) — 竞赛数据包
- [LeRobot](./lerobot.md) — `kuavo-manip-open` / LeTools-Learning 数据格式与训练栈
- [人形机器人](./humanoid-robot.md) — 硬件品类总览
- [Manipulation](../tasks/manipulation.md) — LET 基础操作任务语境
- [Unitree](./unitree.md) — 另一全尺寸/人形硬件主线对照

## 推荐继续阅读

- OpenLET 社区：<https://openlet.openatom.tech/>
- LET-Base-Dataset：<https://atomgit.com/OpenLET/LET-Base-Dataset>
- 乐聚官网：<https://www.lejurobot.com/zh>

## 参考来源

- [lejurobot.md](../../sources/sites/lejurobot.md) — 官网产品/方案策展
- [openlet-openatom.md](../../sources/sites/openlet-openatom.md) — 数据社区与仓库索引
