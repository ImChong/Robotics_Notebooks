---
type: overview
tags: [humanoid, hardware, tactile, end-effector, imu, category-hub]
status: complete
updated: 2026-12-08
related:
  - ../concepts/dexterous-hand-payload-core-metrics.md
  - ./humanoid-hardware-101-technology-map.md
  - ./humanoid-hardware-101-integrated-actuators.md
  - ../concepts/visuo-tactile-fusion.md
  - ../methods/grasp-pose-estimation.md
  - ../entities/sunday-robotics.md
  - ../entities/sunday-robotics-act2.md
  - ../entities/xyz-deux.md
  - ../entities/twindex.md
original:
  - ../../sources/blogs/wechat_humanoid_hardware_101_ch06_sensing_end_effectors.md
  - ../../sources/sites/xyzcorp-deux.md
sources:
  - ../../sources/blogs/wechat_humanoid_hardware_101_ch06_sensing_end_effectors.md
  - ../../sources/blogs/wechat_human_five_humanoid_hardware_101.md
  - ../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md
  - ../../sources/sites/xyzcorp-deux.md
  - ../../sources/sites/x2robot-twindex.md
summary: "Humanoid Hardware 101 · 06 传感与末端 — 梳理外感知/本体感知/四类触觉原理与行业瓶颈，以及两指到多指末端执行器的单位经济性与控制权衡。"
---

# Humanoid Hardware 101 · 06：传感与末端执行器

## 一句话定义

本页归纳人形与通用操作机器人在 **通用外/本体传感器、触觉皮肤与末端执行器构型** 三层上的物理原理、BOM 占比、供应链约束及「低自由度任务手 vs 仿人灵巧手」的工程选型权衡。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IMU | Inertial Measurement Unit | 惯性测量单元，由陀螺仪与加速度计组成（100–1000 Hz 平衡反馈） |
| BOM | Bill of Materials | 物料清单，硬件零部件成本构成 |
| DoF | Degrees of Freedom | 自由度；人类手约 27 DoF，商业手常在两指/三指/多指间取舍 |
| MEMS | Micro-Electro-Mechanical Systems | 微机电系统，消费电子/车规级低成本 IMU 来源 |
| PVDF | Polyvinylidene Fluoride | 聚偏氟乙烯，压电触觉聚合物材料（存在专用化工供应链瓶颈） |

## 为什么重要

- **多模态传感互补而非单一万能：** 没有一种传感器能同时覆盖距离、速度、外观与微米级接触力；头/腕相机受益于消费电子红利成为大模型主输入，而专有力和触觉传感直接冲击整机成本与可靠性。
- **手部复杂度主导成本与维修率：** 人类单手有 27 块骨、27 DoF 与 ~17,000 个触觉感受器；原文估算高精度灵巧手中 **触觉传感可占单手 BOM 约 40%**，最精密的五指手单价超 5 万美元并面临严重散热与控制瓶颈。
- **「实用够用」构型分化：** 面对工业与家务场景，许多团队放弃 24-DoF 仿人手，转向 **两指利用环境约束** 或 **三指夹持器 + 1:1 采数手套**（如 Sunday Robotics 与 XYZ DEUX）换取单位经济性与可采数闭环。

## 核心原理

### 1. 通用传感器（外感知与本体感知）

- **外感知（环境几何与动态）：**
  - **激光雷达（LiDAR）：** 测距抗光照变化但对反光/透明/吸光表面较弱；常装头部/躯干用于导航建图而非四肢操作，量产去留仍存争议。
  - **雷达（Radar）：** 无线电波穿透烟尘/衣物并直接测速，适合作安全预警层，但空间分辨率过低、不能用于精细抓取。
  - **相机家族：** 普通 RGB 成本低生态大但缺力与深度；**事件相机** 以微秒级异步变化检测滑移初发与接触瞬间；**深度相机** 量测表面凹陷毫米级几何；**热成像** 仅作材质与人机交互补充。
- **本体感知（内状态与平衡）：**
  - **磁敏位置传感：** 嵌入屏蔽关节内部追踪转角，易受外部磁/金属干扰。
  - **力扭矩传感器：** 测量腕部微米级金属形变以实现主动柔顺与碰撞检测，但供应链面向航天/实验室、校准昂贵且量产小众；行业在「专用力矩传感 vs 低摩擦 QDD 电流/双编码器估计」之间持续权衡。
  - **IMU：** 100–1000 Hz 高频角速率与线加速度反馈，不受水下/无光/无 GPS 环境限制。

### 2. 触觉传感器（原理对比与行业瓶颈）

| 物理原理 | 核心机制 | 优势 | 主要短板 | 原文提及代表厂商 |
|----------|----------|------|----------|------------------|
| **光学式（基于相机）** | 相机拍摄弹性体形变图案 | 空间分辨率高、擅测剪切力与微滑移 | 光路需要厚度导致指尖笨重、帧率带延迟 | Contactile、Sharpa、Daimon、ETC |
| **光学式（光纤）** | 测量导光纤维受压后光强衰减 | 无电无金属、强抗 EMI（适用 MRI/高压） | 无精细空间几何与边缘纹理 | Sony、Sunny Optical |
| **压阻 / 压电式** | 受压改变电阻 / 应变产生瞬时电荷 | 薄片易裁剪、可贴手套或皮肤；压电擅测冲击振动 | 难测剪切力；压电电荷泄漏不适测恒力 | TE、PI、TDK、Honeywell |
| **电容式** | 极板间距改变触发电容量变化 | 极轻触摸灵敏度黄金标准、响应鲜活 | 极易受电磁噪声、静电与接地不良干扰 | Tashan Tactile Sensing |
| **磁敏式** | 软基体内嵌磁体 + 霍尔阵列测多向位移 | 擅长剪切、滑移与多自由度（至 6-DoF）接触运动 | 体积难做到极薄，且受周围钢制工具/磁场干扰 | Paxini |

- **四大系统级瓶颈：** 端侧传感器数据带宽与中央算力竞争、全身皮肤布线与供电复杂度、缺少「像素/帧」级通用触觉表征与基准、PVDF 与可拉伸互连材料供应链稀缺。

### 3. 末端执行器构型与五维评价

- **手指数量谱系：** **两指**（借助桌面/躯干充当「虚拟第三指」实现手内重定向；Physical Intelligence、Generalist、Dyna、Fauna 等采用）→ **三指**（「一指对两指」形成大支撑面防柔性衣物塌陷并支持电钻/手电筒功能抓持；**Sunday Robotics 夹持器 + Skill Capture Glove**、韩国 **DEUX + Glove X**、自变量 **TwinDEX** 同属此路）→ **四指**（舍小指减成本）→ **五指及五指以上**（兼容人类工具与假肢但散热/重量/成本剧增）。
- **驱动与关键力学：** 全驱动（实验室为主）vs 欠驱动（连杆/肌腱自适应包络，商业主流）vs 肌腱远置驱动（手指轻但带摩擦与蠕变）vs 液压/气动；原文强调 **腕部灵活性往往比手指数量更关键**，五维评价必须在 **灵巧性、鲁棒性、力重比、可控性与成本** 间取舍。

```mermaid
flowchart TD
    TOP["传感与末端执行器权衡"] --> GEN["通用传感器 (MEMS IMU + 相机模组 · 汽车/消费电子规模)"]
    GEN --> EST["间接力感知 (电机电流 · 关节扭矩估计 · 足部接触) → 算法成熟可减冗余降 BOM"]
    TOP --> TAC["触觉传感 (四类原理 · 高精度灵巧手可占单手 BOM ~40% · 带宽/供电/标准化瓶颈)"]
    TOP --> EE["末端执行器构型分化"]
    EE --> DEX["全驱动多指手 (24+ DoF · 成本>5万$ · 散热与耐久挑战)"]
    EE --> PRAG["务实商业形态 (两指借环境约束 / 三指任务夹爪: Sunday · DEUX + Glove X · TwinDEX)"]
```

## 工程实践

- **传感器先看任务瓶颈而非堆料：** 若视觉无严重遮挡且执行器背驱性良好，优先评估头/腕 RGB + 电机电流估计能否覆盖需求，避免过早引入昂贵专用腕部力矩与高密触觉带来的标定与维修债。
- **采集硬件与末端同步共设计：** 若目标包含可变形衣物或高频工具抓取，采用「三指夹持器 + 1:1 采集手套/外骨骼」（Sunday、DEUX、TwinDEX）可显著降低手–爪运动学重定向损失。
- **触觉选型匹配真实物理量：** 抓易碎滑移件看剪切灵敏度（光学/磁敏），手套力记录与防撞保护看轻薄法向力层（压阻/电容），强电磁环境看光纤式。

## 局限与风险

- **行业科普综述口径：** 原文为 2026-06 公众号长篇第一性原理综述，其中「触觉占单手 BOM ~40%」「五指灵巧手超 5 万美元」等为量级估算与行业经验判断，实际采购需按具体量产批量与传感密度重算。
- **技术演进快速：** 通用触觉接口标准（如触觉模型预训练数据集）与低成本腕部六维力传感正快速变化，特定厂商代表列举仅反映原文发布时点（2026-06）观察。

## 关联页面

- [周日机器人（Sunday Robotics）](../entities/sunday-robotics.md) — Memo 27-DoF 与三指 IP67 手 + Skill Capture Glove 1:1 产业案例
- [ACT-2 / Sunday Robotics](../entities/sunday-robotics-act2.md) — Memo 家用平台与三指叠衣 Solve 实例
- [DEUX（XYZ）](../entities/xyz-deux.md) — 半人形服务机器人 + 三指手 + Glove X 商业样本
- [TwinDEX](../entities/twindex.md) — 三指外骨骼–同构手共设计；无本体采数（自变量，闭源）
- [灵巧手负载与核心指标](../concepts/dexterous-hand-payload-core-metrics.md)
- [灵巧手关节传动与微型减速结构选型](../concepts/dexterous-hand-joint-transmission-selection.md) — 手指内部减速结构（微型行星/谐波/摆线/蜗杆/丝杠）与远置腱绳 vs 关节内置耦合选型
- [Humanoid Hardware 101 技术地图](./humanoid-hardware-101-technology-map.md)
- [集成执行器](./humanoid-hardware-101-integrated-actuators.md)
- [产业与成本地缘](./humanoid-hardware-101-supply-chain-economics.md)
- [视觉触觉融合](../concepts/visuo-tactile-fusion.md)
- [抓取姿态估计](../methods/grasp-pose-estimation.md)

## 参考来源

- [Humanoid Hardware 101 · 06 章节精读（967–1284 行）](../../sources/blogs/wechat_humanoid_hardware_101_ch06_sensing_end_effectors.md)
- [wechat_human_five_humanoid_hardware_101.md](../../sources/blogs/wechat_human_five_humanoid_hardware_101.md)
- [wechat_humanoid_hardware_101_2026-06-01.md](../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md)
- [xyzcorp-deux.md](../../sources/sites/xyzcorp-deux.md) — DEUX 三指手与 Glove X 产品归档
- [x2robot-twindex.md](../../sources/sites/x2robot-twindex.md) — TwinDEX 三指外骨骼共设计归档

## 推荐继续阅读

- [Humanoid Hardware 入门 101 原文（human five，2026-06-01）](https://mp.weixin.qq.com/s/10hYwFzC1EuCypFVzC6QGQ)
- [Sunday Robotics Technology（三指手与 Skill Capture Glove）](https://www.sunday.ai/technology)
- [XYZ DEUX 产品与 Glove X 页面](https://xyzcorp.imweb.me/DEUX)
