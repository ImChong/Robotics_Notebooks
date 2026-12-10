---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2510.03529"
summary: "现有手术机器人（如 da Vinci）昂贵、专用、只在高资源医疗中心普及，难以广泛部署。人形机器人能直接在为人设计的环境（含手术室）里工作、无需大改基础设施，是一条更可部署的路。LapSurgie 提出首个基于人形机器人的腹腔镜遥操作框架：让 G1 人形握住现成的手动腕式腹腔镜器械，核心是一套满足远心点（RCM）约束的逆映射策略，把操作者手部目标位姿解算成器械手柄该摆的姿态，从而精确控制未经改装的市售手术工具；再配一个带立体视觉实时反馈的控制台。14 人用户研究（peg-transfer）显示：在精度上人形系统可与 dVRK 金标准相当（新手 p=0.386，外科医生甚至更优），但完成时间明显更慢——证明了用人形机器人做微创手术遥操作的可行性，同时也暴露了速度瓶颈。"
original: ../../sources/papers/humanoid_pnb_lapsurgie.md
sources:
  - ../../sources/papers/humanoid_pnb_lapsurgie.md
related:
  - ./paper-humanoid-surgeon-in-vivo-laparoscopy.md
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# LapSurgie

**LapSurgie: Humanoid Robots Performing Surgery via Teleoperated Handheld Laparoscopy** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：07_Teleoperation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

现有手术机器人（如 da Vinci）昂贵、专用、只在高资源医疗中心普及，难以广泛部署。人形机器人能直接在为人设计的环境（含手术室）里工作、无需大改基础设施，是一条更可部署的路。LapSurgie 提出首个基于人形机器人的腹腔镜遥操作框架：让 G1 人形握住现成的手动腕式腹腔镜器械，核心是一套满足远心点（RCM）约束的逆映射策略，把操作者手部目标位姿解算成器械手柄该摆的姿态，从而精确控制未经改装的市售手术工具；再配一个带立体视觉实时反馈的控制台。14 人用户研究（peg-transfer）显示：在精度上人形系统可与 dVRK 金标准相当（新手 p=0.386，外科医生甚至更优），但完成时间明显更慢——证明了用人形机器人做微创手术遥操作的可行性，同时也暴露了速度瓶颈。

## 英文缩写速查

| 缩写 | 全称 | 解释 |
|---|---|---|
| RCM | Remote Center-of-Motion | 远心点约束：器械必须绕固定的切口点转动，腹腔镜手术的核心力学约束 |
| MIS | Minimally Invasive Surgery | 微创手术 |
| dVRK | da Vinci Research Kit | da Vinci 手术机器人研究套件，本文作金标准对比 + 提供 MTM 主手 |
| MTM | Master Tool Manipulator | dVRK 的主手操作器，作遥操作输入手柄 |
| HMD | Head-Mounted Display | 头戴显示（GOOVIS G3 Max），呈现立体内窥镜画面 |
| TRF | Trust-Region Reflective | 信赖域反射算法，用于求解逆映射的非线性最小二乘 |

## 为什么重要

- **「通用人形 = 可部署手术平台」**：核心论点是**部署性**——人形能直接进现成手术室、操作现成器械，绕开专用手术机器人的成本与基础设施壁垒。
- **逆映射是关键**：把被动器械显式建模 + RCM 几何约束，比硬 IK 更能稳定驱动手动腕式工具，思路可迁移到其他「人形操作现成人类工具」场景。
- **速度是主要短板**：完成时间约为 dVRK 的 2 倍，受控制方案复杂度与系统延迟拖累，是落地前必须攻克的瓶颈。
- **限制**：① 仅 14 人、以新手为主，泛化性待验证；② 仅 peg-transfer 单一受控任务，未测真实复杂术式；③ 从未真实临床部署；④ 逆映射需器械专属运动学参数，灵活性受限；⑤ 硬件设计、控制效率、几何建模精度均需提升。

## 流程总览

```mermaid
flowchart TD
    subgraph CON["操作端控制台"]
        M["dVRK MTM 手柄 + 脚踏"]
        D["GOOVIS G3 Max 头戴立体显示"]
    end
    M -->|"目标器械尖端位姿 Ptt"| IM
    M -->|"夹爪开合映射到 0-60°"| SV["舵机手指驱动夹钳开合"]
    subgraph INV["逆映射控制（RCM 约束）"]
        IM["被动腕式器械运动学建模：θ1, θ2 → 尖端 θ3 = kθ1, θ4 = kθ2"] --> OPT["带软关节限位的残差最小化（TRF 求解）→ 目标手柄 1 位姿"]
        RCM["ArUco 标定 RCM 位置 xrcm"] --> IM
        OPT --> EE["加偏置得到机器人末端目标位姿 Pee*"]
    end
    EE --> G1["Unitree G1 人形：双手经耦合支架夹持现成腹腔镜器械"]
    SV --> G1
    G1 --> TASK["RCM 约束训练盒内 peg-transfer 操作"]
    ENDO["人形前方内窥镜（双目）"] --> D
    TASK -.- ENDO
    CON -.- ROS["ROS2 网络通信"] -.- G1
```

图依据：论文 §III-A、§III-B / Fig. 2、Fig. 4、Fig. 5

## 核心机制

1. **首个人形腹腔镜遥操作框架**：证明通用人形机器人可在不改基础设施的前提下执行微创手术遥操作，开辟「手术机器人去专用化」的新路。
2. **RCM 约束下的逆映射重定向**：把被动腕式器械建模为运动链，闭式 + 优化求解手柄位形，精确驱动**未改装的现成手术工具**。
3. **沉浸式立体控制台**：dVRK MTM + 双目内窥镜 + 头戴立体显示，提供接近临床的遥操作体验。
4. **系统化用户研究**：14 名受试（含 2 名外科医生）在标准化 peg-transfer 上与手动、dVRK 金标准三方对比。

方法拆解（深读笔记小节）：逆映射策略（核心）；远心点（RCM）约束；硬件构成。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

1. **手术机器人太贵太专用**：da Vinci 等平台成本高、依赖专用基础设施，只在高资源医院普及，难规模化下沉。 2. **能否用「通用人形」替代专用手术机器人？** 人形机器人可直接在为人类设计的手术室里操作现成器械，部署门槛低——但此前从未有人让人形执行腹腔镜手术。 3. **关键技术难点**：手动腕式腹腔镜器械是**被动运动链**，且必须满足**远心点（RCM）约束**（绕切口点转动）。如何把操作者的手部意图精确映射到这种无主动驱动、带 RCM 约束的器械上？

**目标**：一套**免改造现成器械、满足 RCM、带实时立体反馈**的人形腹腔镜遥操作框架，并用用户研究验证可行性。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html> |
| arXiv | <https://arxiv.org/abs/2510.03529> |
| 机构 | UC San Diego（ARCLAB，Michael C. Yip 组）等 |
| 作者 | Zekai Liang, Xiao Liang, Soofiyan Atar, Sreyan Das, Zoe Chiu, Peihan Zhang, Calvin Joyce, Florian Richter, Shanglei Liu, Michael C. Yip |
| 发表 | 2025-10-03（arXiv v1；v2 2026-02-16） |
| 项目主页 | [UCSD ARCLAB 论文页](https://ucsdarclab.com/autopublication/lapsurgie-humanoid-robots-performing-surgery-via-teleoperated-handheld-laparoscopy/) |
| 源码 | 截至当前未见公开代码仓库（以 arXiv 后续版本 / 项目页为准） |
| 笔记阅读日期 | 2026-06-23 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**LapSurgie 押的是「部署性」而不是「性能」：用通用人形握住未经改装的现成腹腔镜器械，绕开专用手术机器人的成本与基础设施门槛，代价是速度。**

- 技术枢纽是 **RCM 约束下的逆映射**：把被动腕式器械显式建模成运动链，用非线性最小二乘（TRF）从操作者手部目标位姿解出手柄该摆的姿态——比硬 IK 更能稳定驱动无主动驱动的工具，思路可迁移到其他「人形操作现成人类工具」的场景。
- 精度侧的结论站得住、速度侧不行：peg-transfer 上与 dVRK 金标准相当（新手 p=0.386，外科医生组甚至更优），但完成时间约为 dVRK 的 **2 倍**，受控制方案复杂度与系统延迟拖累。
- 证据边界很窄：仅 14 名受试且以新手为主、只测 peg-transfer 单一受控任务、从未真实临床部署；逆映射还依赖器械专属运动学参数，换器械即需重新建模，灵活性受限。
- 工程状态：截至当前未见公开代码仓库；同团队 [Humanoid Surgeon（Nature 2026）](./paper-humanoid-surgeon-in-vivo-laparoscopy.md) 已把该框架推进到 **in vivo 猪模型胆囊切除术**，是判断这条路线可行性的后续观察点。

## 与其他工作对比

- 与 [paper-humanoid-surgeon-in-vivo-laparoscopy](./paper-humanoid-surgeon-in-vivo-laparoscopy.md)、[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- **活体升格：** 同团队 [Humanoid Surgeon（Nature 2026）](./paper-humanoid-surgeon-in-vivo-laparoscopy.md) 将 LapSurgie 框架推进至 **in vivo 猪模型腹腔镜胆囊切除术** 系统评估

## 关联页面

- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。
- [机器人视觉感知](../methods/robot-visual-perception.md)：了解视觉观测与机器人接口。

## 参考来源

- [humanoid_pnb_lapsurgie.md](../../sources/papers/humanoid_pnb_lapsurgie.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html>
- 论文：<https://arxiv.org/abs/2510.03529>
- [arXiv PDF](https://arxiv.org/pdf/2510.03529)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§III 方法（A 人形腹腔镜遥操作系统、B 手动腕式器械逆映射控制）；§IV-V 实验与讨论仅略读。

## 推荐继续阅读

- [机器人论文阅读笔记：LapSurgie](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html)
