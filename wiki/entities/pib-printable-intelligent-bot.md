---
type: entity
tags: [humanoid, education, open-source, 3d-printing, ros2, raspberry-pi]
status: complete
updated: 2026-12-11
project_id: pib-printable-intelligent-bot
code: https://github.com/pib-rocks/pib-backend
summary: "pib：德国 isento GmbH 的可完全 3D 打印开源人形，当前 pib#5（Raspberry Pi 5、ROS 2 Humble），AGPL-3.0，已用于超过 150 所学校。"
related:
  - ./humanoid-robot.md
  - ./open-source-humanoid-hardware.md
  - ../concepts/ros2-basics.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
original:
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
sources:
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
---

# pib（printable intelligent bot）

## 一句话定义

**pib（printable intelligent bot）** 由德国 isento GmbH 开发，是可完全 3D 打印的开源人形机器人，软件在 GitHub 组织 [pib-rocks](https://github.com/pib-rocks) 下发布（后端 [pib-backend](https://github.com/pib-rocks/pib-backend)，STL [pib-stls](https://github.com/pib-rocks/pib-stls)）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ROS 2 | Robot Operating System 2 | 机器人中间件 |
| PETG | Polyethylene Terephthalate Glycol | 推荐打印耗材 |
| AGPL | GNU Affero General Public License | 网络著佐权许可证 |
| BOM | Bill of Materials | 物料清单 |

## 为什么重要

- 教育场景落地规模较大的 3D 打印人形，软硬件文档完整。
- 在微信文章《想进入机器人领域吗？学习这18个开源项目就够了》中排第 **5** 位。

## 核心机制与要点（据文章）

- 当前主推 pib#5：Raspberry Pi 5 机载计算，支持 ROS 2 Humble、Cerebra 浏览器界面、Blockly 和 Python。
- 机械部分全部可打印（推荐 PETG），最小打印体积约 220×220×250 mm；STL 与 BOM 在官网免费下载。
- 软件 AGPL-3.0；文章称已用于超过 150 所学校，社区超过 1800 人。

## 工程实践

- 按官网 STL/BOM 打印采购，装好 Pi 5 后用 Cerebra 或 Blockly 做第一批动作，再接 ROS 2。
- 以上规格与许可证均出自文章叙述，**未逐项核对官方仓库**；动手前请以官方 README/BOM 为准。

### 源码运行时序图

对应官方仓库 [`pib-rocks/pib-backend@ba7ea99`](https://github.com/pib-rocks/pib-backend/tree/ba7ea99)（包含 Flask 服务端 `pib_api/flask/run.py` -> `app.py`、积木编程前端 `pib_blockly` 与硬件能力层 `pib_capability`）。以下按已核对后端模块展示树莓派控制入口链路：

```mermaid
sequenceDiagram
    autonumber
    actor UI as "pib_blockly / pib_api Client"
    participant Flask as "pib_api/flask/run.py (app.py)"
    participant Cap as "pib_capability"
    participant HW as "人形关节舵机与外设"

    UI->>Flask: 发送 Blockly 动作脚本或 REST/WebSocket 控制指令
    Flask->>Cap: 解析机器人动作与参数映射为关节控制调用
    Cap->>HW: 驱动舵机与传感器执行对应动作并回传状态
```

## 机制与架构图

```mermaid
flowchart LR
    A["官网下载 STL 与 BOM"] --> B["3D 打印机械结构 (PETG)"]
    B --> C["装配与机载计算 (Raspberry Pi 5)"]
    C --> D["入门编程 (Cerebra / Blockly / Python)"]
    D --> E["ROS 2 Humble 集成与扩展"]
```

## 局限与风险

- 本页仅基于一篇第三方公众号文章，规格数字可能随版本变化。
- 仓库迁移、分叉和许可证以官方当前状态为准。

## 关联页面

- [humanoid-robot](./humanoid-robot.md)
- [open-source-humanoid-hardware](./open-source-humanoid-hardware.md)
- [ros2-basics](../concepts/ros2-basics.md)
- [机器人开源项目 18 例（微信 GitHubStore）索引](../overview/robot-open-source-wechat-githubstore-18-projects.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：pib 在 Raspberry Pi 5 上集成 ROS 2 Humble、Cerebra 界面与 Python 控制接口，构成开源教育人形软件栈。
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：pib 全身机械结构基于可免费下载的 STL 模型与 BOM 清单进行 3D 打印制造与装配。

## 推荐继续阅读

- [pib-rocks](https://github.com/pib-rocks)

## 参考来源

- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)
