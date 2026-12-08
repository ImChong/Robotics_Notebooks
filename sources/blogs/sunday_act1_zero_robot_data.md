# ACT-1: A Robot Foundation Model Trained on Zero Robot Data

> 来源归档（blog / Sunday Robotics 官方）

- **标题：** ACT-1: A Robot Foundation Model Trained on Zero Robot Data
- **类型：** blog
- **作者：** Sunday Team
- **原始链接：** <https://www.sunday.ai/blog/no-robot-data>
- **发表日期：** 2025-11-19
- **入库日期：** 2026-12-08
- **抓取方式：** 官方博客页面直接抓取（Python urllib HTML 解析与全文通读）
- **一句话说明：** Sunday Robotics 发布首个家用机器人基础模型 **ACT-1**——以与 Memo 三指手 1:1 共设计的专利 **Skill Capture Glove**（由美国各地 Memory Developers 在真实家庭中采数）+ **Skill Transform** 运动学/视觉对齐（自报 **90%** 转换成功率）实现「零遥操作机器人数据」预训练，并展示 Table-to-Dishwasher、基于 3D 地图的未见 Airbnb 零样本清桌、叠袜子与制作意式浓缩咖啡等长时程与灵巧操作任务。
- **核对范围：** 通读 `https://www.sunday.ai/blog/no-robot-data` 完整博文正文，核对数据瓶颈论点、Skill Capture Glove 1:1 机械共设计、Skill Transform 90% 转换口径、Table-to-Dishwasher、3D 地图零样本未见家庭迁移、叠袜子/制浓缩咖啡与长尾家居样本及未定量边界。
- **通读：** 已完成

## 核心摘录（归纳，非全文）

### 1. 数据死锁与「本体失配」重框

- **核心论点：** LLM 得益于互联网语料，但机器人缺乏互联网规模的真实操作数据；传统遥操作制造「没智能无法规模部署、没规模部署就没数据」的死锁。
- **解决路径：** 解决 **embodiment mismatch problem**——只要手套在几何形状与传感器布局上与机器人手部 1:1 对齐，地球上 80 亿人的日常动作即可直接转化为机器人训练数据。
- **机械「甜点区」取舍：** 人类五指难以用机械硬件完全复刻；Sunday 围绕功能性抓取（宽物体范围、喷壶/电钻等工具使用、把手/细绳）把 **Skill Capture Glove**（左）与 **Memo 三指手**（右）共设计为完全一致的几何与传感布局。

### 2. Skill Capture Glove 与 Skill Transform

| 组件 | 核心机制 | 公开口径与边界 |
|------|----------|----------------|
| **Skill Capture Glove** | 专利可穿戴采集手套，与 Memo 三指手几何与传感器布局 1:1（含力传感器、相机、关节电位计） | `/technology` 页注明；Wired 2025-11-19 报道单副约 **$400**，已向美国各地 Memory Developers 寄出数千副 |
| **Skill Transform** | 对齐不同身高、臂长及手臂视觉外观，消除人类手臂特征并转为机器人视角与运动学轨迹 | 博客自报将手套数据转为等价机器人数据的成功率为 **90%**（未披露分母、失败判定标准与脚本细节） |
| **ACT-1 基础模型** | 历时一年多搭好手套、Skill Transform 与 Memo 硬件后，在最近 90 天内训练出的首个基础模型 | **零遥操作机器人数据（zero teleoperation data）**；未公开模型参数量、架构、训练步数与数据总小时数 |

### 3. 核心展示任务与零样本泛化

1. **Ultra Long-Horizon Mobile Manipulation（Table-to-Dishwasher）：**
   - 从餐桌清理红酒杯、陶瓷盘、金属餐具，倒掉厨余并放入洗碗机、启动洗碗。
   - 单次任务自报包含 **33 次独特交互 / 总计 68 次灵巧交互**、涉及 **21 种物体**、移动距离超 **130 ft**。
   - 展示单手同时轻握两只高脚红酒杯不破碎（力敏控制）、毫米级精准插杯入架、单手拾取两件餐具，以及利用 Memo 全身工作空间。
2. **Zero-Shot Generalization to Unseen Homes（未见 Airbnb 房屋）：**
   - 在完全未见过且无环境专有微调的多个 Airbnb 住宅执行清桌与装载洗碗机。
   - 训练时将策略条件化在环境 **3D 地图（3D maps）** 上，使模型学会读取 3D 地图定位洗碗机和餐桌，而非死记特定房屋布局（作者自称据其所知为首个在单一端到端模型中同时包含长程操作与地图条件导航的基础模型）。
3. **Advancing the Frontier of Dexterity：**
   - **叠袜子（folding socks）：** 从杂乱衣物堆成对识别取出、精密捏取结合高力拉伸及多指卷团入篮，应对高可变形与自遮挡。
   - **意式浓缩咖啡（pulling an espresso shot）：** 拿起手柄（portafilter）执行 **空中压粉（mid-air tamp）**（毫米级双臂协同）、利用全身发力旋紧锁入咖啡机并按键萃取。
4. **Capturing the Long Tail of Living（真实家庭长尾）：**
   - Memory Developers 在各自真实居家环境中采数，捕捉洗碗机旁的猫、中途嗅探桌面物体的狗、多样房间装修与台面水果篮等真实分布。

### 4. 开放状态核查（步骤 2.5）

- 博文页内及底部相关文章仅包含 YouTube 预告、Wired 报道及招聘链接，**未提供** GitHub、Hugging Face、模型权重、数据下载或论文 PDF 链接。
- 2026-12-08 同步核查官方 GitHub 组织 `github.com/sunday-robotics`（5 个 Apache-2.0 基础设施 fork，0 机器人仓）与 Hugging Face（0 模型/数据集），确认为 **全栈闭源**。

## 对 wiki 的映射

- [`wiki/entities/sunday-robotics-act1.md`](../../wiki/entities/sunday-robotics-act1.md) — ACT-1 主实体页（机理、1:1 手套、Skill Transform 与局限边界）
- [`wiki/entities/sunday-robotics.md`](../../wiki/entities/sunday-robotics.md) — Sunday Robotics 公司总览节点
- 后续演化对照：[`wiki/entities/sunday-robotics-act2.md`](../../wiki/entities/sunday-robotics-act2.md)、[`wiki/entities/sunday-memo-home-beta.md`](../../wiki/entities/sunday-memo-home-beta.md)

## 可信度与使用边界

- 属公司官方技术博客预览，非同行评审论文；文内除 Table-to-Dishwasher 的交互计数（33 unique / 68 total / 21 objects / >130 ft）与 Skill Transform **90%** 转化率外，**未公布任务成功率、试验总次数、数据总时长与基线对比**。
- 「零机器人数据」指不依赖遥操作轨迹（*without a single trajectory of teleoperation data*），依赖专有 **Skill Capture Glove** 穿戴数据与 **Skill Transform** 管线；与后续 **ACT-2**（允许少量 in-house Memo 后训练与失败恢复微调）口径不同。
- 未开源代码、权重与训练数据，第三方无法复现或独立验证模型架构与 3D 地图条件导航细节。
