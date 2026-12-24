# Whole-Body Coordination in Mobile Manipulation: When, How, and to What End?

- **论文：** <https://arxiv.org/abs/2612.37522>
- **全文：** <https://arxiv.org/pdf/2612.37522v1> · <https://arxiv.org/html/2612.37522v1>
- **版本：** v1（2026-12-22），92 页
- **作者：** Douyu Wu、Yinghua Hong、Gengxiong Zhuang（共同第一作者）、Zhixu Yue、Zhiyuan Zhu、Hong-Wei Ding、Ji Wu、Xirui Li、Shu Han、Fengyuan Yang、Jinli Liao、Luying Huang、Qingqiu Huang、Tong Wu、Gui-Song Xia、Xiaoqing Ye（通讯及项目负责人）
- **机构：** 武汉大学（Wuhan University）、复旦大学（Fudan University）、香港大学（The University of Hong Kong）、威斯康星大学麦迪逊分校（University of Wisconsin–Madison）、新加坡国立大学（National University of Singapore）、同济大学（Tongji University）、清华大学（Tsinghua University）
- **项目页：** <https://captain-robotics.github.io/mobile-manipulation-survey/>
- **仓库：** <https://github.com/captain-robotics/mobile-manipulation-survey>（综述站点和目录）
- **核对范围：** PDF 正文 §§1–9（pp.1–45）、附录 A–D（pp.46–52，表 A.1–A.4、B.1、C.1、D.1）、图 1–15、表 1、文后 575 条参考文献目录；未逐篇通读 575 篇被引作品。项目网站直接 HTTP 获取成功，核对中英文 README、index.html、关键站点加载、评测交互和数据构建入口。未跑机器人实验。
- **通读：** 已完成

## 综述组织

- §§1–3：开门示例区分任务串联与真正的移动—操作耦合，并用 Planning、Acting、Controlling 三功能而非三固定模块划分责任。规划可直接生成底盘/手部工具命令；策略可做长时程规划；WBC 若生成未来身体轨迹也承担 Acting。区分工具型通用模型、动作原生机器人模型；二者并非互斥。
- §4、附录 A：四类数据 22 条真机遥操作、47 条传感器人体示范、34 条人类视频、45 条仿真，共 148 条目录项；82 条有可报告或可推算时长。命令和测量分开、校正时钟偏移不消去物理执行延迟、保留底盘和双臂活动的重叠与失败恢复，接触/力不能仅靠视频保证。避免把不同子集、视角视频时长、动作原语与轨迹计数相加。
- §5、附录 B：身体部位关节空间/任务空间、WBC 运动目标、程序/技能，五种坐标参考（世界、底盘、TCP、物体、相机）。例如初始底盘坐标的末端位姿为初始至未来底盘变换乘未来底盘到手的变换，不要重复计算移动底盘的贡献。动作编码区分绝对、相对 chunk 起点、逐步增量及连续/离散/潜变量；物理 DoF 与编码宽度、padding、潜变量维度不可混淆。
- §6、附录 C：42 个评测中成功率 40、过程 23、耗时 16、距离 4、算力 6、碰撞 7、稳定 4、空间精度 8、决策精度 8、泛化 28、鲁棒恢复 10。七个代表能力范围内仅三组具备两类系统结果；不同设置不能横向作统一排行榜。LocoMan 71–85 任务固定 SONIC 与接口，WB-WAM 55.67%、π0.5 40.00%；跪地拾物再站起的四任务合计分别 7/80、8/80，不能由总分定位失败环节。
- §§7–9、附录 D：区分受控 Demo、现场试点、日常部署证据；63 个产业报告条目 2022–24/2025/2026 分别 6/15/42，不是全行业规模统计。提出长程时空协调、全身接触与动态、不确定性安全、跨本体表示、数据/持续学习、诊断式评估六类难点。

- 对 wiki 的映射：[移动操作中的全身协调综述](../../wiki/entities/paper-whole-body-coordination-mobile-manipulation.md)。
- [官方站点核对](../sites/mobile-manipulation-survey.md) · [网站源码](../repos/mobile-manipulation-survey.md)。
