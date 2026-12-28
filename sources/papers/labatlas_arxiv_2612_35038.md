# Measuring progress in embodied AI for autonomous scientific experimentation (LabAtlas)

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.35038 · [PDF v1](https://arxiv.org/pdf/2612.35038v1)
- **作者：** Yuming Fu、Yiming Luo、Lirong Zeng（共同一作）、Feifei Chen、Jiahao Tang、Yixuan Ye、Linjie Li、Yang Bai、Haochen Han、Wenci Xin、Xuehao Tian、Weijia Wu、Alex Jinpeng Wang（后两位通讯作者）
- **机构：** Central South University、University of Washington、Ludwig Maximilian University of Munich、Pengcheng Laboratory、Singapore-MIT Alliance for Research and Technology、National University of Singapore
- **日期：** 2026-12-21，arXiv v1。
- **项目页：** https://csu-jpg.github.io/LabAtlas.github.io/
- **代码：** https://github.com/CSU-JPG/LabAtlas
- **数据：** https://huggingface.co/datasets/CSU-JPG/LabAtlas
- **核对范围：** 2026-12-28；通读 arXiv v1 PDF 共57页，正文 §1–5、附录 A–F（资产目录全部45任务、功能和过程模型、控制与时间、评测接口与预算、完整结果表、统计分组及案例），以正文和附录证据为准；另核查项目页、官方仓库固定提交及 HF 数据卡。未运行独立仿真评测。
- **通读：** 已完成

## 问题与构建

45个任务，8个学科、10个平台（单/双臂夹爪及灵巧手、移动双臂；平台与任务匹配，不随机）。185目录资产（56仪器、49附件、30容器、50实验室），353个判据、4–17每任务。规程取自文献、教案和厂家技术资料；三阶段建设功能仪器 USD、工作站布局、轨迹，Planner-Executor-Verifier循环与人工核查；专家复放通过353条件且作者报告100%可重放。碰撞、接触由仿真处理，额外过程模型追踪材料量及仪器读数；不把估算参数伪装成实测物理数据。附录B的模型一致性检查（如弹簧平衡误差、气体平衡 PV 一致性、液体输运/仪器读数）只是模拟内部一致性，真实物理器材需独立测量。

## 评估实现

Harbor 两容器隔离（agent 8CPU/4GB RAM/10GB磁盘，simulation 16CPU/32GB与GPU），固定场景及种子。公开 RobotClient `spec/status/observe/inspect_camera/fk/ik/submit/reset`，相机640×480，图像与标定变换、深度按需返回，隐藏对象真值/评分。关节次序由 spec 提供、IK目标世界坐标米和 wxyz 四元数，控制保持/插值。7任务120Hz、34任务240Hz、4任务480Hz，每步记录状态，均600模拟秒上限。思考时暂停；墙钟7200秒，纯渲染时间扣除，与模型请求重叠计费；1500固定（RGB、深度单计）+100自由视角图像，2次重置。跨 episode 累计预算、最后 episode 评分；Gemini 4 Carbon 有1次减预算恢复例外。事件、状态、持续时间判据独立，持续时间中断则重计，私有 verifier 验证可信记录、任务/条件及 pass/status 一致性，缺失无效记录为基础设施失败。参考动作复放用于确认任务可解，不是 agent 得分。

## 主要结果与误差分析

表1：8个模型-harness 组合、高推理、固定任务各1次，共360次。GPT-6.3 Astra 26/45、260/353、MCR 76.8%；GPT-6.2 Astra 15/45、165/353、53.8%；Sol 7/45、159/353、49.3%；Opus 5.5 7/45、108/353、35.0%；Gemini Carbon 6/45、82/353、26.8%；Neon 7/45、100/353、33.0%；Kimi 0/45、27/353、7.8%；DeepSeek 1/45、42/353、14.3%。全部360次69完整成功，29任务至少一个 agent 成功、16无人完成；独立成功合并不会创造新完整试验。难以完成的任务有149条件，最佳单次合计76，跨 agent 条件并集79。34任务272次试验要求操作+观测：81次全部物体/仪器操作通过但24次漏观测；70次连样本处理都通过仍14次漏观测。11/19仅差一个判据的试验漏观测。相同8/9分在单摆（计时区间不足）和光谱测量（最后归位位置容差超限但两读数有效）的意义不同。实验观察包含持续时间，不可由单帧推断。全部不完整291次中236次未超墙钟或步数，186次使用了两个重置仍失败；湿实验16/168、物理仪器42/144、仪器分析11/48。样本制备只有1/56；10条件及以上只2/72。附录D统计是描述性分组；同任务重复试验未做，不应分离跨 harness 的模型因素或硬件因果因素。

## 局限

科学问题和规程预先给定；验证物理可观察证据是否形成，不独立评价科学理解、假设发现或实验设计。真实实验存在未涵盖的标定漂移、接触不确定、噪声与化学复杂性；单场景单试验、样本组不均衡。源码/数据发布不能直接证明现实操作安全或独立复现。

## 对 wiki 的映射

- [LabAtlas](../../wiki/entities/paper-labatlas.md) — 实验级/判据级评分、仿真验收边界。
- [官方源码](../repos/labatlas.md) · [项目页](../sites/labatlas.md) · [数据](../datasets/labatlas.md)
