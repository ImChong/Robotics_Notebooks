---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-wiki-grx-models
code: https://github.com/FFTAI/Wiki-GRx-Models
original:
  - ../../sources/repos/wiki-grx-models.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/wiki-grx-models.md
summary: "傅利叶 GRx 本体的 URDF、网格和部分 GR2/GR3 的 MuJoCo MJCF，另附组装、预览、参数导出和网格简化脚本。"
institutions:
  - fourier
---

# Wiki-GRx-Models：傅利叶 GRx 本体模型资产

## 一句话定义

**[Wiki-GRx-Models](https://github.com/FFTAI/Wiki-GRx-Models/tree/7d96c758f048fe1bf92b3258864d94771ae0c093)**：傅利叶 GRx 本体的 URDF、网格和部分 GR2/GR3 的 MuJoCo MJCF，另附组装、预览、参数导出和网格简化脚本。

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

先选 GR-1/2/3 的具体机型和末端组合；URDF 描述连杆和关节，MeshCat 预览及质量、限值导出是离线工具，不属于训练或控制链。固定树可见部分 GR2/GR3 的 MJCF，不见 USD 资产。

## 工程实践

- 对照机型与末端版本选 URDF，检查左右末端链接、网格 URI 和关节顺序。脚本把手部根链接以 fixed joint 装到对应 end-effector link，并复制 STL。
- 预览时传本地 --package-dirs，避免脚本默认路径指向作者机器。网格简化脚本用 PyMeshLab 做二次误差边折叠；改网格后另核对碰撞几何。

## 局限与风险

- 独立脚本之间没有代码调用；时序表示人工工作流。无左右匹配文件时装手脚本的解包可能失败；没有从可加载模型推断惯量或真机对齐正确。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 源码运行时序图

入口：仓库主体是 URDF / MJCF / 网格资产，没有训练或部署主程序；可运行的只有 `scripts/` 下四个独立的 Python 命令行工具（用法见 `scripts/scripts_usage.md`）。下图为其中按文档串联的“装手 → 预览 → 导出参数”流程：`python scripts/add_end_effecor.py <基座 urdf> <手部文件夹>`。

```mermaid
sequenceDiagram
    participant U as 用户
    participant AE as scripts/add_end_effecor.py generate_urdf
    participant FS as 资产目录（基座 urdf / Dexterous_hand/*/urdf, meshes）
    participant UL as scripts/urdf_loader.py robot_loader
    participant PIN as Pinocchio + MeshCat
    participant UP as scripts/urdf_parameter.py extract_urdf_parameters

    U->>AE: python add_end_effecor.py <urdf_path> <hand_folder>
    AE->>FS: ET.parse(基座 URDF)
    AE->>FS: get_hand_file(hand_folder/urdf, left / right)（按文件名含 left / right 匹配）
    AE->>AE: attach_hand：复制手部 link/joint，新增 fixed joint 挂到 left_end_effector_link / right_end_effector_link
    AE->>FS: copy_hand_stl：meshes 复制到基座 urdf 上级的 meshes 目录
    AE->>FS: 写出 <基座名>_<手型>.urdf 到基座 urdf 上级的 urdf 目录
    U->>UL: python urdf_loader.py <新 urdf> --duration N
    UL->>PIN: RobotWrapper.BuildFromURDF(free-flyer 根关节)
    UL->>PIN: MeshcatVisualizer.initViewer / loadViewerModel / display / displayCollisions
    UL->>UL: time.sleep(duration)
    U->>UP: python urdf_parameter.py <新 urdf> --mass --effort --limit --velocity
    UP->>FS: 解析 URDF，写出 {urdf 名}_parameters.json（质量、力矩、限位、速度）
```

图依据：[FFTAI/Wiki-GRx-Models@7d96c758](https://github.com/FFTAI/Wiki-GRx-Models/tree/7d96c758f048fe1bf92b3258864d94771ae0c093)。完整 README、根 LICENSE 和四个独立脚本的用法，核对 add_end_effecor.py、urdf_loader.py、urdf_parameter.py、mesh_compresser.py 的入口与输出；从树核实资产格式，不逐项验证网格或动态参数。 上图为人工串接步骤；未运行代码。

## 参考来源

- [官方仓库固定提交 `7d96c758`](https://github.com/FFTAI/Wiki-GRx-Models/tree/7d96c758f048fe1bf92b3258864d94771ae0c093)。固定树根 LICENSE 为 GPL v3 文本。
- [Wiki-GRx-Models 源码归档](../../sources/repos/wiki-grx-models.md)（<https://github.com/FFTAI/Wiki-GRx-Models>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [傅利叶智能 官方组织](https://github.com/FFTAI)
