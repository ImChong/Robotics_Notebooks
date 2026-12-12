---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-477.md
sources:
  - ../../sources/repos/rank500-20261212-477.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/astribot_descriptions.md
summary: "星尘智能 开源项目 astribot_descriptions（本体模型资产）：提供星尘智能机器人在仿真和ROS工具链中使用的描述文件与模型资产。…"
institutions:
  - astribot
---

# astribot_descriptions

## 一句话定义

**astribot_descriptions** 是 [星尘智能](https://github.com/Astribot-Dev) 公开的 **本体模型资产** 开源项目：提供星尘智能机器人在仿真和ROS工具链中使用的描述文件与模型资产。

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
| 机构 | 星尘智能 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/Astribot-Dev |

### 项目流程图

依据 [Astribot-Dev/astribot_descriptions](https://github.com/Astribot-Dev/astribot_descriptions) 仓库 README 与目录结构：

```mermaid
flowchart TD
  LFS["git lfs pull 拉取模型载荷"] --> CHK["python3 tools/check_assets.py 对照 manifest.json (SHA-256) 校验资产与引用"]
  CHK --> S1["astribot_s1/"]
  CHK --> T1["astribot_t1/"]
  S1 --> MESH["mesh/ (DAE / OBJ / STL 与贴图)"]
  T1 --> MESH
  S1 --> MJCF["model/mjcf/robot/ (s1.xml / s1_kinematic.xml 与片段)"]
  T1 --> MJCF2["model/mjcf/robot/ (t1.xml / t1_kinematic.xml 与片段)"]
  S1 --> URDF["model/urdf/astribot_whole_body.urdf"]
  T1 --> URDF
  S1 --> SDF["model/sdf/astribot_whole_body.sdf"]
  T1 --> SDF
  MJCF --> TOOL["仿真与 ROS 工具链加载"]
  MJCF2 --> TOOL
  URDF --> TOOL
  SDF --> TOOL
```

## 原文边界核对

S1 和 T1 均有动态 MJCF、运动学 MJCF 及整机 URDF/SDF，官方说明各格式的参数和坐标约定可不同。

描述资产不是控制器；不能假定不同格式里的惯量、坐标可直接混用。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `astribot_descriptions` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 源码运行时序图

以下时序图基于仓库资产校验脚本 `tools/check_assets.py` 的实际实现编写：

```mermaid
sequenceDiagram
  participant CLI as 维护者 / CI
  participant Script as tools/check_assets.py
  participant Manifest as manifest.json
  participant FS as astribot_s1/ 与 astribot_t1/

  CLI->>Script: python3 tools/check_assets.py
  Script->>Script: __main__ 调用 check(Path(__file__).resolve().parents[1])
  Script->>Manifest: 读取 manifest.json 并校验 schema_version == 1
  loop 遍历 manifest["files"] 每条 entry
    Script->>FS: 校验路径位于 astribot_s1 或 astribot_t1 且非符号链接/越界
    Script->>FS: 分块读取文件并检测是否为未拉取的 Git LFS 指针头
    Script->>Script: 计算 size 与 SHA-256 并核对 entry["size"] / sha256 / lfs_oid
  end
  Script->>FS: rglob("*") 扫描 astribot_s1/ 与 astribot_t1/ 实际文件集合
  Script->>Script: 计算 actual - expected 检查未登记资产
  Script-->>CLI: print(json.dumps(result, indent=2)) 并 sys.exit(0 / 1)
```

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-477.md)

- [astribot_descriptions 源码归档](../../sources/repos/astribot_descriptions.md)（<https://github.com/Astribot-Dev/astribot_descriptions>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [星尘智能 官方组织](https://github.com/Astribot-Dev)
