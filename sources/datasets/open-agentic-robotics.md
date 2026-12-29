# Open Agentic Robotics (OAR) v0.1

- **数据集：** [固定 HF revision](https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/tree/6ed7c5b198bdeb80675769c07e3eb1940cef473d)，2026-12-10 创建，2026-12-23 05:54 UTC 最近更新；非 gated。
- **机构：** Open Agentic Robotics Community。
- **核对范围：** 固定 revision 根 README、FORMAT、LICENSE、manifest、14 源 README、14 源 manifest SHA256、toolkit/reader.py 和 example.py 全部核读；独立合成 JSONL/TAR/ZIP 的6条 reader 断言通过。未下载全量媒体、校验每个媒体文件或执行记录中的动作。
- **通读：** 已完成
- **代码：** [数据读取工具](https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/tree/6ed7c5b198bdeb80675769c07e3eb1940cef473d/toolkit)
- **许可：** [MITNC-1.0](https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/blob/6ed7c5b198bdeb80675769c07e3eb1940cef473d/LICENSE) 仅约束 OAR 原创软件、标注、汇编等，并有特定主体排除条款，不等于 OSI MIT 或普遍非商业许可；第三方记录分别保留原授权。AgentRoboCritic NOASSERTION 有原作者再分发授权但第三方素材仍需核对。

## 数据规格与证据边界

- 根 manifest 列 14源、365配对、128719 records、8,261,534 events、4,091,863 TAR成员、2,593,957 actions、4,182,020图像出现。逐源 manifest SHA256 14/14 一致，逐源计数求和128719记录/365配对，817,014,405,120 bytes 媒体 +12,709,827,403 bytes episode 文件=829,724,232,523 bytes。非已下载体积，重复资产不代表去重后的独立图像数量。
- 来源计数：ACaP162、Agent-as-Policy YAM117/Sim17399、AgentRoboCritic768、CaPtain LIBERO2036/SO101555、EFE10015、EP-1007298、FastRUA3557、Guava2268、PEAR LIBERO76081/Real148、RAX15、Robocurve8300。
- 训练切片只可用 actor 当时确实看见的记录；evaluation outcome、后来反馈、辅助相机、恢复的命令和验证器不是默认输入。PEAR LIBERO 76081 含成功52516、失败17454、未知/中断6111；1,211,204 响应、1,204,549解析动作、1,203,340至少执行一步。PEAR real 148（53成功、95失败），不应作为同一基准的训练和 held-out。Robocurve 8241完整、59前缀；RAX 一条 session 可含多次尝试。
- Guava 精选成功样本，不能计算原始成功率；按原 episode family 做分组切分，保留训练文本与恢复标签区分。EFE 10015 仿真记录禁止默认训练读取，realrobot_set 是模拟数字孪生；EP-100 7298 仿真，CC BY4.0，须带明确训练资格。
- 45,232 次工具调用涉及 2,374 episode 标记 prior_coordinate_convention_unverified；标记表示无法验证行动 agent 事先获知绝对/相对约定，不代表一定错误。未标记亦可能未审计，EP-100 还有 episode 级标记。event_id/tool_call_id 定位。
- 原始标准库 reader 验证6项：默认过滤缺资格 EFE/EP100 和显式 false、include_ineligible=True 包含全4条合成记录、读 TAR 内 bytes+SHA、读嵌套 ZIP 成员、错误 hash 拒绝、跨 shard URI 拒绝。合成 fixture 非真实媒体回放或策略训练。记录中代码不执行。

[独立节点](../../wiki/entities/dataset-open-agentic-robotics.md)
