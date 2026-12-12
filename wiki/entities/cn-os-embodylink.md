---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-496.md
sources:
  - ../../sources/repos/rank500-20261212-496.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/embodylink.md
summary: "越疆科技 开源项目 Embodylink（数据集/Benchmark）：面向越疆机器人提供数据采集、标注、模型训练管理和遥操作工具入口。…"
institutions:
  - dobot
---

# Embodylink

## 一句话定义

**Embodylink** 是 [越疆科技](https://github.com/embodied-dobot) 公开的 **数据集/Benchmark** 开源项目：面向越疆机器人提供数据采集、标注、模型训练管理和遥操作工具入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 越疆科技 |
| 类别 | 数据集/Benchmark |
| 官方组织 | https://github.com/embodied-dobot、https://github.com/Dobot-Arm |

## 原文边界核对

上游文档分别说明 Qt 和 Python 环境，再描述 EmbodyLink 主程序打包。

打包成功与硬件或数据链路运行是两个验收项，未做运行核验。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `Embodylink` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 源码运行时序图

仓库含两部分：`DobotRXStudio/`（Qt 上位机，`DobotRXStudio.pro`）与 `DobotRXTool/`（上位机依赖的 Python 独立小工具）。DobotRXStudio 下的 `.cpp`、`.pro` 及绝大多数 `.h` 文件在仓库中是加密文本（文件头为 `%TSD-Header-###%`），无法阅读，因此上位机内部调用链不画；下图只覆盖可读的 `DobotRXTool/robotformatapp`（训练格式转换）。`DobotRXTool/readme.md` 称它由 DobotRXStudio 调用，但调用方源码不可读，此处不作验证。

入口：`python main.py -file <json配置绝对路径>`（`DobotRXTool/robotformatapp/main.py`；readme 说明用 pyinstaller 打包为 `robotformatapp`）。

```mermaid
sequenceDiagram
    participant Caller as 调用方（DobotRXStudio 或命令行）
    participant Main as robotformatapp/main.py formatFile()
    participant H as hdf5filewriter.py HDF5FileWriter
    participant L as lerobotfilewriter.py LeRobotFileWriter
    participant Raw as 采集数据目录（N.pkl + 相机图片）
    participant Out as 输出（.hdf5 或 LeRobot 数据集）

    Caller->>Main: python main.py -file config.json
    Main->>Main: 读取 JSON，取 format 与 config
    alt format == "hdf5"
        loop 每个录制回合配置
            Main->>H: parseHdf5 → process_dataset(cfg)
            H->>Raw: load_dataset()：读 pkl 得到 qpos、action、各相机图片路径
            H->>H: load_annotation()（标注 JSON）
            H->>Raw: load_camera_images_from_file()：按 crop_img 裁剪并缩放
            H->>Out: save_hdf5()：写 observations/qpos、action、annotation，图片 JPEG 压缩后写入 images/<cam>
        end
    else format == "lerobot"
        Main->>L: parseLeRobot → process_dataset(config)
        L->>Out: 若 save_dir 已存在则删除；create_empty_dataset(robot_type="atom")
        loop 每个回合目录 all_record_dir
            L->>Raw: load_data()：读图片、state、action、task
            L->>Out: populate_dataset：dataset.add_frame(...)，save_episode()
        end
    else 其他
        Main-->>Caller: 打印“不支持的文件格式”
    end
```

另一个小工具 `DobotRXTool/pklparserapp/main.py`（`python main.py --dir <目录> --begin <起> --end <止>`）把 `N.pkl` 逐个转为 `cache/N.pkl.json`，无进一步调用链。

图依据：Dobot-Arm/Embodylink@b9d1603，读过 README.md、DobotRXTool/readme.md、DobotRXTool/robotformatapp/{main.py、hdf5filewriter.py、lerobotfilewriter.py（部分）}、DobotRXTool/pklparserapp/main.py；DobotRXStudio 目录文件为加密文本，未能读取。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照任务设置、接口与评估指标。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-496.md)

- [Embodylink 源码归档](../../sources/repos/embodylink.md)（<https://github.com/Dobot-Arm/Embodylink>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：Dobot-Arm/Embodylink@b9d1603，读过 README.md、DobotRXTool/readme.md、DobotRXTool/robotformatapp/main.py、hdf5filewriter.py、lerobotfilewriter.py（部分）、DobotRXTool/pklparserapp/main.py；DobotRXStudio 目录源码为加密文本，未能读取；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [越疆科技 官方组织](https://github.com/embodied-dobot)
