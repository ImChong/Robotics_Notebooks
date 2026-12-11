# LapSurgie: Humanoid Robots Performing Surgery via Teleoperated Handheld Laparoscopy
- **核对范围：** 已提取并核对 arXiv:2510.03529 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** LapSurgie: Humanoid Robots Performing Surgery via Teleoperated Handheld Laparoscopy
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html>
- **分类：** 07_Teleoperation
- **arXiv：** <https://arxiv.org/abs/2510.03529>
- **入库日期：** 2026-07-10
- **一句话说明：** 现有手术机器人（如 da Vinci）昂贵、专用、只在高资源医疗中心普及，难以广泛部署。人形机器人能直接在为人设计的环境（含手术室）里工作、无需大改基础设施，是一条更可部署的路。LapSurgie 提出首个基于人形机器人的腹腔镜遥操作框架：让 G1 人形握住现成的手动腕式腹腔镜器械，核心是一套满足远心点（RCM）约束的逆映射策略，把操作者手部目标位姿解算成器械手柄该摆的姿态，从而精确控制未经改装的市售手术工具；再配一个带立体视觉实时反馈的控制台。14 人用户研究（peg-transfer）显示：在精度上人形系统可与 dVRK 金标准相当（新手 p=0.386，外科医生甚至更优），但完成时间明显更慢——证明了用人形机器人做微创手术遥操作的可行性，同时也暴露了速度瓶颈。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via](../../wiki/entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md).

## 对 wiki 的映射

- [paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via](../../wiki/entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md)
- 分类父节点：[paper-notebook-category-07-teleoperation](../../wiki/overview/paper-notebook-category-07-teleoperation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html>
- 论文：<https://arxiv.org/abs/2510.03529>
