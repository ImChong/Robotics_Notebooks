# The Robotics Data Market（@TheDataAsset）

- **类型：** X 长文，独立数据经纪人行业观察。
- **作者：** jake（`@TheDataAsset`，自述在第一视角/具身智能/机器人数据许可领域担任独立数据经纪人）
- **发布日期：** 2026-12-13（`2026-12-13T21:41:57.000Z`）
- **原文：** https://x.com/TheDataAsset/article/2132229563442970904
- **同文/分享入口：** [状态贴](https://x.com/TheDataAsset/status/2132229563442970904)；[站内短链](https://x.com/i/article/2132150036343427073)
- **辅助译介：** [汇智网中文译介](https://www.hubwiz.com/blog/robotics-data-market/)（此前用于线索定位，不再作为唯一依据）
- **核对范围：** 2026-12-14 通过 `agent-reach`（`web` / `jina`）完整获取并通读英文原文全篇，覆盖：引言与 Physical AI 5 类划分、6 类数据采集装置阶梯（Teleop / UMI / Tactile Gloves / Multi-Cam / Stereo / Raw Mono）、3 档地区饱和度（中印东南亚 / 拉美 / 美欧）、3 类买方需求与 5 层供给网络、6 步订单履约流程、7 类线下参与行业、实地撮合案例、后续趋势判断与作者反方自省。文中转述的外部机构数据或未具名撮合案例未逐一追查各自一手出处，保留作作者转述或行业假设。
- **通读：** 已完成

## 核对笔记

- **作者立场与样本口径：** 原文为从业一个月后的经纪人观察随笔（"spent the last month working as a broker"），并明确附带商业撮合入口（"DMs are open"），不属于有随机抽样框的行业普查或受控实验。
- **6 类采集装置阶梯（从信息最丰富/最稀缺到最趋饱和）：**
  1. **Robot Teleop Rigs**：VR 头显+手柄、上半身外骨骼、主从 leader arms；记录精确电机指令、关节角与真实接触；全职操作员在数据工厂倒班采集，慢、重硬件、成本高。
  2. **UMI (Handheld Grippers)**：轻量化手持夹爪配腕部相机（及小镜面/深度传感），约 500 美元手持装置替代约 50,000 美元真机进入真实厨房/仓库/门店，动作与真机机械臂近 1:1 映射，仍受限于定制治具、标定与熟练度。
  3. **Tactile and Force-Sensing Gloves**：有线智能手套，布满压力/弯曲/力传感器，常配头戴或胸挂相机；捕捉抓握力、滑动与触觉，但手套脆弱易损耗，在真实场景中依然稀缺。
  4. **Multi-Cam Body Rigs**：2/4/6 相机加腕部相机，多机位（头、胸、肩、腕、胯、工位视角）时间同步，应对双手复杂操作中的前臂/物体遮挡，用于重建 3D 手–物交互。
  5. **Stereo Egocentric Rigs**：双目/深度头带、安全帽、胸带或研究用智能眼镜，常配 IMU 追踪头部运动；较 6 相机/手套更轻、更易扩展，佩戴舒适度与无感性直接影响年采集小时数与人员留存。
  6. **Raw Mono Egocentric**：GoPro 或手机单目 2D 视频（无深度、无腕视角、无力数据）；门槛低、快速饱和，文中提及 Hugging Face 上已有 10,000 小时免费单目数据集，模型只能猜测深度和握力。
- **地区饱和度分层：**
  - **已饱和（中国、印度、东南亚）**：基础单目/双目现货库已被大量训练；买方对「名为独家实则非独家」产生信任问题，且实验室普遍追求地理多样性。
  - **爬坡中（拉丁美洲）**：正在组建采集团队，早期供给多为汽修厂等专业场景的手机与智能眼镜画面，贴近美国时区与作业风格。
  - **刚起步（美国及西欧）**：买家需求高（部署环境贴近真实目标市场），但受制于场地业主不愿出借场地与安装侵扰性设备、反大科技/AI 情绪以及工人抵触头戴设备；作者判断安全眼镜形态等既有穿戴装备更具落地优势，并预测未来 60–90 天美国数据存在溢价。
- **3 类买方与文中转述例证（未逐一独立核实）：**
  - **Robot-brain labs（软件优先）**：`@physical_int`、`@SkildAI`、`@EmboAI`；需要跨本体 teleop + 低成本多样化人类视频预训练；文中转述 Skild 先用仿真+互联网人视频预训练再在 teleop 微调，Physical Intelligence 认为人类视频需配合「人手到机器人动作转换」才有效。
  - **Robot Makers and Deployers**：`@Figure_robot`、`@1x_tech`、`@Tesla_Optimus`、`@sundayrobotics`、Dyna、Persona；文中转述 Figure 结合第一视角人视频预训练与自有「robot pilots」，1X 用 900 小时第一视角人视频训练世界模型再用 70 小时机器人数据微调，Sunday 称零遥操作，Dyna/Persona 依赖自有现场部署数据。
  - **Big Tech and world-model builders**：`@GoogleDeepMind`、`@Meta`、`@OpenAI`、`@VeedaAI`、NVIDIA；文中转述 Meta V-JEPA 2 预训练超 100 万小时视频，DeepMind 在 12 个月机队采集后把真实人视频视为下一可扩展数据源，OpenAI 据传有约 100 名遥操作员，NVIDIA 提出人视频+合成+机器人数据的「data pyramid」。
- **5 层供给枢纽与 6 步履约流程：**
  - 供给并非「采集者→中间商→实验室」单线，而是由 **Enterprise Data Platforms**（Scale / Mercor / Toloka）、**Managed Collection Shops**（Mecka / Dexset / Build AI / FS studio）、**Staffing/Crowd/Outsourcing**、**Data Owners & Operating Businesses**（工厂、仓库、餐饮厨房、酒店洗衣保洁、技工工地、专业实验室、地产物业——文中提及 Figure 与 Brookfield 合作）与 **Independent Brokers**（匹配已有素材/场地与买家并清理排他与权利）组成的网络。
  - 6 步交付：Spec sheet（规格书）→ Samples / paid pilot（样片或付费试采）→ Setup & validation（发套件、培训、同步标定与试跑）→ Consent & rights（逐人签授权、随片段流转的同意记录、人脸打码、录制前签 IP 协议——最易毁单环节）→ QC & acceptance（预置验收标准、只按通过小时计费、拒收率见真章）→ Ramp & delivery（按 LeRobot / MCAP / HDF5 / WebDataset 格式放量交付）。
- **作者自省边界：** 通用单目视频趋于商品化、「50 万小时不限内容」大单减少、指标从总小时转向稀有工位/任务覆盖度；但作者也坦承「30 年经验屋顶工的锤击手感、时机与经验」很难被头戴相机、手套或 6 相机背带完整捕获。

- **Wiki：** [机器人数据市场：独立经纪人的观察](../../wiki/entities/thedataasset-robotics-data-market.md)
