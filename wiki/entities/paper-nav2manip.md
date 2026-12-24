---
type: entity
project_id: nav2manip
arxiv: "2612.20732"
project: https://pku-epic.github.io/Nav2Manip-Web/
status: complete
updated: 2026-12-23
tags: [paper, vla, vision-language-navigation, mobile-manipulation, sim2real, pku, tsinghua, galbot]
summary: "Nav2Manip 用一套 VLA 从跨房间语言导航连续完成右臂抓取，通过不对称时间记忆与相关噪声流匹配共享底盘和臂动作空间；模拟训练、Galbot G1 零样本实机验证，正式代码待发布。"
original:
  - ../../sources/papers/nav2manip-arxiv-2612-20732.md
  - ../../sources/sites/nav2manip-project.md
sources:
  - ../../sources/papers/nav2manip-arxiv-2612-20732.md
  - ../../sources/sites/nav2manip-project.md
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-3d-ic-joint-navigation-manipulation-planning.md
---

# Nav2Manip：用统一 VLA 完成导航到抓取

## 一句话定义

同一个视觉语言动作策略持续理解路线级指令、选择可抓取的站位并控制底盘、躯干、右臂和夹爪完成取物，不在导航与抓取间切换独立学习策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLNM | Vision-Language Navigation and Manipulation | 按语言导航并物理操作 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| ATM | Asymmetric Temporal Memory | 非对称时间记忆 |
| CANF | Correlation-Aware Noise Forcing | 条件相关噪声源 |
| KV | Key-Value Cache | 注意力键值缓存 |
| TCP | Tool Center Point | 工具中心点 |
| SR / CR | Success Rate / Completion Rate | 无违规成功率 / 忽略违规的完成率 |

## 为什么重要

导航到桌边不代表能抓到瓶子：最近的底盘站位可能挡住机械臂路径，长程指令途中还需要记住已经走过的门与目标。Nav2Manip 将导航、最后一米站位和抓取放入同一动作空间，并将过往记忆与当下视觉分流。

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学（Peking University）、清华大学（Tsinghua University）、银河通用机器人（Galbot） |
| 作者 | Jiahang Liu、Tianyu Xu、Wenbo Cui、Renshuo Chi、Zhiyong Wang、Lu Yue、Minghan Li、Jiawei Chen、Ruochen Xu、Zhizheng Zhang、He Wang |
| 论文 | arXiv v1，2026-12-13，25页，含补充§8–10 |
| 本体 | 银河通用 Galbot G1：全向轮式底盘、可升降躯干、双7DoF臂（仅右臂用于抓取），不同于宇树 G1 |
| 发布 | [项目页](https://pku-epic.github.io/Nav2Manip-Web/) 的 Code、Benchmark & Data 均 Soon；未找到正式模型权重或可运行政策代码 |

## 核心原理

- **不对称时间记忆（ATM）**：从当前回合20Hz头部左相机历史序列均匀抽最多16帧（短回合全用）；共享 SigLIP 的每帧 16×16 token 网格做4×4平均池化，256→16 tokens/frame，16帧仅256 tokens。保留当前三相机的每幅256 tokens。对历史相对年龄截断30s；0.1–30s间16个对数间隔周期的 sin/cos，加线性与对数年龄，得到34维，MLP 34→256→2048（SiLU，末层零初始化）。当前图像年龄为0。VLM prefix 历史/当前图像/语言/状态可双向注意；动作专家和 CANF 均屏蔽历史 token 的直接 KV，仅通过已经融合历史的当前表示得到上下文。
- **相关噪声（CANF）**：每个动作坐标一个查询，共11个512维 query，4层 Transformer 对接语言骨干最后4层 KV（15–18），不另跑一次骨干。各未来步预测11维均值、11×11下三角因子 Γ，55个非对角元素由查询对共享头生成；正对角保证正定协方差。均值限 ±1.5、对角约0.70–1.42、非对角 ±0.1（归一化动作单位）。源噪声为 z=μ+Γε，ε~N(0,I)，每个未来步独立采样；这是同一时刻坐标间的相关性，不是直接对整个50步×11维轨迹建立550×550协方差。两输出头从零初始化使初始源为标准高斯。
- **训练统一策略**：以 π0.5 base 初始化 PaliGemma（SigLIP + 18层 Gemma-2B）与 Gemma-300M flow-matching action expert。流匹配直接回归 z−a，损失经噪声采样传播至 CANF，不另加协方差监督。推理10 Euler 步从噪声到动作。除视觉编码器外训练全部参数；状态 token 以0.15概率遮蔽。20k更新×全局batch1024、128加速器 BF16，AdamW 峰值1e−4，1k warmup、余弦至1e−5。输出用训练动作1%和99%分位数归一化。

## 流程总览

```mermaid
flowchart TD
    S["MuJoCo 专家生成状态与动作轨迹"] --> D["20Hz 物理快照 + Isaac Sim 离线渲染"]
    D --> A["路线 Fine / Coarse 指令 + clean/recovery 训练数据"]
    O["当前三路 RGB、22D 状态、指令"] --> V["π0.5 VLM prefix"]
    M["至多16张头部历史图像"] --> T["池化 + 相对时间嵌入"]
    T --> V
    A --> V
    V --> K["已融合历史的当前 KV"]
    K --> C["CANF 11坐标查询：条件均值与 Cholesky"]
    C --> N["每步相关初始噪声"]
    K --> E["流匹配 Action Expert"]
    N --> E
    E --> Q["50 × 11D 动作块"]
    Q --> X["IK / 躯干关节 / 底盘控制"]
    X --> O
```

虚拟数据生成的专家是离线老师，并不在学习策略部署时切换到专用导航策略。

## 数据、输入输出与执行接口

320 furnished scenes 来自 Kujiale/VLNVerse 与自建住宅生成流程，500+物体、200+平台。训练数据含280个训练场景和20个 eval-seen 场景，另20个 eval-unseen 排除训练；未见物体40、平台25。每个布局2–6物体，至少两种目标被专家成功拾取才保留。老师有仿真特权状态、A*路径、底盘站位与 IK 碰撞等六步筛选；短程1–3m，长程3–20m，基座 pure-pursuit 上限0.5m/s、0.8rad/s。末端扰动0.18–0.30m/35–65°或目标切换触发重新规划；保留父回合和介入帧供历史拼接。语言示范由视觉语言模型根据路线帧与运动信息标注。

总训练67,449条（293.4小时，21.1M帧）。其中 clean 30,309、末端扰动恢复20,293、换目标恢复16,847；另已生成1000小时以上，并非均用于论文训练。MuJoCo 3.4物理0.5ms、专家40Hz、记录20Hz；Isaac Sim 5.1 回放快照离线渲染，导出 LeRobot v3.0、四路 H.264、41关节空间状态/动作。**原始记录接口不同于模型的22D/11D接口。**

| 模型 I/O（§8.3.1、§9.1） | 维度及分组 |
|---|---|
| 当前图像 | 头左640×480，左右腕各400×224，入网均224×224 |
| 当前 proprioception | 22D：底盘速度3、躯干1、左臂7、左夹爪1、右臂7、右夹爪1、头2；离散成语言 token，与指令合计最多500 token |
| 历史 | 头部左图历史最多16帧，不含历史腕图 |
| 动作 | 11D：机身坐标底盘增量 Δx/Δy/Δθ (3)、躯干高度目标(1)、右 TCP 平移/旋转增量(6)、二值夹爪命令(1) |
| 长度及节拍 | 50×11，20Hz名义输出轨迹（2.5s）；仿真5步0.25s重查一次，仅执行首5步；真机异步重规划另见下 |

论文列出各字段/分组，未开放适配器字段顺序与旋转参数化、实际机器人驱动 ID、低层电机 PD 频率；不把上表推定为已确认的逐索引协议。

## 实验与评测

Nav2Manip-Bench：1600冻结初态，Seen/Unseen×Short/Long 各400条，每个回合有 Fine / Coarse 两指令。短、长时限是60/120秒**模拟时间**；同步推理期间物理不走时。1379条有专家成功轨迹证书，221条只有静态可行性证书（其中至少一方法达到无违规成功107条）；不要视作全部1600条已被专家执行验证。诊断类别可交叠：Obstacle-Aware Manipulation 373、Manipulation-Aware Navigation 338、Disambiguation 143、regular 797。

任务完成要求两指稳定夹持、举离支撑、5个步不滑落、右末端回到 rest pose（0.10m容差）。违反条件包括非目标物位移超过1cm/旋转超过5°、场景穿透超过1cm、导航碰到可动物体或自碰；违规不立即终止但丢失严格SR。导航时0.30m圆柱近似，在首次臂/躯干/夹爪运动时切到完整几何且重叠即结束，这一仿真切换并非硬件碰撞检测。

## 导航到抓取基线对比

| 方法 | Fine 严格 SR | Coarse 严格 SR | Fine 最终持目标 | Fine CR |
|---|---:|---:|---:|---:|
| π0.5 |25.8%|20.6%|58.2%|37.1%|
| GR00T N1.6 |3.2%|1.4%|13.6%|12.4%|
| OpenWAM |7.8%|3.8%|25.4%|22.4%|
| NavFoM |1.8%|0.8%|15.2%|13.2%|
| MemoryVLA |0.6%|0.4%|7.6%|3.4%|
| NavFoM + π0.5 |11.9%|7.4%|41.9%|27.2%|
| Nav2Manip |45.6%|38.5%|68.9%|61.8%|

表1/10：平均42.1% vs π0.5 23.2%（作者报告提升18.8个百分点，舍入口径），两阶段基线9.7%。Fine 的 Reach 3m 为87.3%，甚至略低于 π0.5 的89.3%，主要收益在后续站位+抓取+无违规，而非单纯更会走。Fine违规40.3%、自碰11.5%、切换重叠8.9%；超时21.8%、错物5.3%（表12）。未见长程 Fine/Coarse 26.5/24.8%；地面目标 Fine→Coarse 60.2→10.6%，粗略指令遗漏地面信息使错物更常见。

- **消融（400个未见长程回合，两指令均值）**：π0.5 12.9 → CANF 16.8 → 加历史18.6 → 全模型25.6；仅保留 CANF 对角项时20.4。比较同样模型接口的不同组件，不把两个消融各自增益直接相加。
- **RoboCasa365**：以 π0.5 另训，只用 RoboCasa365 官方训练集；50任务×50回合=2500，12D动作、32历史帧（2×2池化至64 tokens），按其特定抽样与200s年龄窗口。总体32.9%，π0.5 16.9%、N1.6 21.9%，并非 Nav2Manip 训练权重零样本迁移。
- **RAX 对照**：50个未见长程子集上 Fine/Coarse 42/30%，Nav2Manip 30/26%。RAX 先探索30个 seen benchmark 回合（17.9h），有自碰预检，每1s查询、执行20步；中位10.7s查询响应、41min墙钟/回合，Nav2Manip 在该子集0.36s查询。同一子集差异不显著，协议不相同，不能推成全榜或真机控制优势。
- **真机（§10）**：Galbot G1，训练仅仿真。4场景各25次，FamilyMart 12/25、卧室17/25、客厅14/25、休息区15/25，合计58/100；人写 Fine/Coarse 指令，成功定义从导航到抓取再回到 rest pose。与仿真的违规检测协议不完全等同。

## 结论

Nav2Manip 的亮点是让导航历史、当下接触视觉与跨坐标动作耦合在一个条件策略中；性能证据覆盖轮式移动取物，但尚不是任意跨房间家务或通用人形控制。

1. 评测导航时应记录最终抓取、站位、回到 rest pose 和违规，而非只计到达。
2. 保留历史的语义价值、阻断低层直接读取过多旧帧是可独立复验的设计选择。
3. 用同数据/同动作空间对照条件相关噪声和独立噪声，并以未见长程作为消融重点。
4. 50步动作块、20Hz时间轴、0.25s仿真重规划与真机1.1s重规划不可混为实时频率。
5. 先分清 Galbot 与 Unitree、真机相机标定与零样本模型权重，然后再谈跨本体。
6. 真机58%与仿真42.1%对应不同场景和判定，不能计算为迁移增益。

## 工程实践

真机局域网 WebSocket 将图像/本体状态发给单 RTX4090 服务端，头图持续流入并在服务器保存回合历史。每块右末端增量经 TRAC-IK 转关节，躯干高度转腿机构目标，底盘增量转速度，并按速度与加速度限制重定时。推理异步，执行上一块时计算下一块，替换未执行部分；实测0.21s服务器推理、约1.1s重规划。不要把0.21s当整个链路或物理控制周期。具体验收需记录动作来源时间、实际驱动接收和过时动作拒收；论文没有提供这些实现细节。

源码运行时序图：**不适用**。项目页正式策略/训练仓库待发布；网页 JavaScript 是手工协方差示意、时间编码和视频播放，不是可运行 Nav2Manip。

## 局限与风险

- §8.6 明确只做单右臂取物（平台/地面），不覆盖放置与跨房多段取放链；Coarse 也保留路线指示，不等同仅给物体和房间名的目标式导航。
- 规则老师偏向先底盘后机械臂，限制同时协调动作的训练覆盖；CANF 提供同一步坐标依赖而不保证轨迹物理可行。
- 仿真以规则专家成功为训练样本过滤门槛；未见场景之外没有跨本体实验证据，零真机微调不等于无 URDF/相机标定或安全监控。
- 2026-12-23 未验证正式代码、完整数据、模型权重开放。网页图表无模型运行，未做GPU/机器人复现。

## 关联页面

- [视觉–语言导航](../tasks/vision-language-navigation.md)
- [移动操作](../tasks/loco-manipulation.md)
- [操作任务](../tasks/manipulation.md)
- [VLA](../methods/vla.md)
- [Sim2Real](../methods/sim2real-transfer-workflow.md)
- [3D-IC](./paper-3d-ic-joint-navigation-manipulation-planning.md)：共享3D交互路点链的联合规划对照，不是同一个端到端策略。
- [导航纵深路线](../../roadmap/depth-navigation.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文原文与补充材料归档](../../sources/papers/nav2manip-arxiv-2612-20732.md)
- [项目页、公开网页脚本和开放边界](../../sources/sites/nav2manip-project.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.20732v1)
- [官方项目与展示](https://pku-epic.github.io/Nav2Manip-Web/)
