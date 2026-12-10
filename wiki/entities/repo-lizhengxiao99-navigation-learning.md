---
type: entity
status: complete
project_id: repo-lizhengxiao99-navigation-learning
updated: '2026-12-10'
tags:
- repo
- github
summary: LiZhengXiao99/Navigation-Learning 的独立仓库级详情；已停止更新的 RTKLIB/GAMP 导航定位源码阅读笔记、流程图与工具索引仓库。
code: https://github.com/LiZhengXiao99/Navigation-Learning
repository_owner: LiZhengXiao99
original:
- ../../sources/repos/repo-lizhengxiao99-navigation-learning.md
sources:
- ../../sources/repos/repo-lizhengxiao99-navigation-learning.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# Navigation-Learning 仓库详情 | LiZhengXiao99/Navigation-Learning

## 一句话定义

`LiZhengXiao99/Navigation-Learning` 是作者本科阶段整理的 GNSS 与导航定位算法中文学习笔记仓库，重点围绕 RTKLIB 与 GAMP 源码阅读、流程图及开源导航数据索引展开（维护者已宣布不再更新）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GNSS | Global Navigation Satellite System | 仓库笔记重点讨论的全球卫星导航系统定位基础 |
| SPP | Single Point Positioning | 第十篇笔记解析的伪距单点定位算法 |
| RTK | Real-Time Kinematic | 第十一篇笔记覆盖的载波相位差分相对定位技术 |
| PPP | Precise Point Positioning | 第十二篇与 GAMP 笔记重点拆解的精密单点定位方法 |

## 为什么重要

RTKLIB 与 GAMP 是 GNSS 精密定位和组合导航领域常用的 C/C++ 开源基线，但其函数调用链与观测值数据结构（RINEX、RTCM、星历与误差改正）对入门者并不直观。该仓库保留了较为完整的中文模块拆解与 Visio/XMind 调用关系图谱，即使在停止更新后，仍适合作为梳理传统 GNSS 源码结构时的目录与术语对照参考。

## 核心机制与资料入口

仓库属于纯文档与图谱笔记库，按主题分板块沉淀学习资料：

1. **RTKLIB 与 GAMP 源码阅读主线**：`01-RTKLIB源码阅读/` 包含工具用法说明（`rnx2rtkp`、`rtkrcv`、`rtknavi`、`str2str` 等）及 12 篇分模块源码解析（从编译调试、基础结构体与时间坐标系统，到观测/电文读取、电离层/对流层误差改正，再到 SPP、RTK/PPK/RTD 与 PPP）；配套提供 `Visio流程图/*.vsdx` 与 `XMind思维导图/*.xmind`；`02-GAMP源码阅读/` 则拆解 GAMP 的后处理、SPP 与 PPP 流程。
2. **数据、硬件与工程索引**：`README.md` 表格串联开源程序、开源数据集记录（`导航定位建图开源数据集记录.md`）、书籍讲座以及 `导航定位设备上手`（GNSS 接收机、IMU、SLAM 相机与激光雷达文档，README 自注完成度约 10%）。
3. **运维与速查附录**：包含 Linux/Vim/Git/Docker/ROS/Conda 等常用指令速查及程序编译调试经验记录。

### 资料结构流程

```mermaid
flowchart LR
    A["README 导航总览"] --> B["01-RTKLIB 源码阅读 (工具用法 + 12篇解析)"]
    B --> C["Visio 流程图 (.vsdx) 与 XMind 思维导图"]
    A --> D["02-GAMP 源码阅读 (SPP / PPP)"]
    A --> E["外围资料整理 (开源数据集 / 设备上手 / 指令速查)"]
```

## 源码运行时序图

**不适用**：本仓库为导航与定位算法（RTKLIB、GAMP 等）的源码阅读笔记、Visio 流程图与 XMind 思维导图合集，且维护者已说明停止更新，不包含可编译或可运行的工程代码入口。

## 工程实践

- **注意停止更新状态与完成度差异**：作者已在仓库描述说明不再更新，且 README 表格提示设备上手（10%）、源码解读（40%）等各板块完成度不一，阅读前应核对目标文件是否为空或草稿。
- **与上游代码交叉核对**：笔记记录了作者学习时期的源码版本理解（含旧版文档目录），工程集成时务必对照 RTKLIB 或 GAMP 官方源码仓库最新实现，不可直接将笔记结论当作接口规范。
- **二进制附件查阅**：大量调用关系图保存为 `.vsdx` 与 `.xmind` 格式，需对应桌面工具打开查看。

## 局限

本文档仅在固定提交 `1dc2591` 对仓库目录树、README 索引与核心笔记标题进行静态核对，未打开 `.vsdx`/`.xmind` 二进制图表，也未逐行对照上游 RTKLIB/GAMP C 源码验证公式与函数细节；本仓库本身不包含可执行代码或评测数据。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/LiZhengXiao99/Navigation-Learning)
- [核对的 README](https://github.com/LiZhengXiao99/Navigation-Learning/blob/1dc259180f36993f1b591c5fa48eadf02c976083/README.md)
- [RTKLIB 源码阅读（一）](https://github.com/LiZhengXiao99/Navigation-Learning/blob/1dc259180f36993f1b591c5fa48eadf02c976083/01-RTKLIB%E6%BA%90%E7%A0%81%E9%98%85%E8%AF%BB/01-RTKLIB%E6%BA%90%E7%A0%81%E9%98%85%E8%AF%BB%EF%BC%88%E4%B8%80%EF%BC%89%E7%A8%8B%E5%BA%8F%E4%BB%8B%E7%BB%8D%E3%80%81%E7%BC%96%E8%AF%91%E8%B0%83%E8%AF%95%E3%80%81%E6%A0%B8%E5%BF%83%E4%BB%A3%E7%A0%81%E5%BA%93%E3%80%81%E5%AD%A6%E4%B9%A0%E5%BB%BA%E8%AE%AE.md)
- [档案与版本信息](../../sources/repos/repo-lizhengxiao99-navigation-learning.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
