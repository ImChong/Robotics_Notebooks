# Versal 官方博客、报告及托管 API

- **类型：** site
- **博客：** https://latentversetech.com/blog/versal.html
- **公司：** https://latentversetech.com/
- **技术报告：** https://latentversetech.com/assets/docs/versal_technical_report.pdf
- **托管 API：** https://versal.latentversetech.com/
- **代码：** https://github.com/LatentVerseTech/Versal
- **核对范围：** 官方博客全文、演示与数值说明、托管API未登录页面的公开协议及常见问题（含模型会话、状态查询、适配器、限额和机器人接入），未进行收费/实际控制请求。
- **通读：** 已完成

博客展示三个真实具身基准与示例、语义/语言单独消融、四任务少样本、Astra双系统及技术综述；预录演示不能证明所有机器人均可直接用。托管API需登录和有效Key，每账号一次性2000次预测（共享、服务受理后扣次，同一会话相同请求ID重试不重复扣）；公开模型ID versal-pro/versal-flash，revision/profile随模型列表返回，未登录无法验证实际可用组合。仅YAM官方Driver可一键安装，其余需适配。托管接口与本地模型接口不同：GET models，POST model-sessions，提交 predictions 返回202排队、轮询 succeeded 读取绝对关节轨迹及时间戳、DELETE session。观测以实际图像尺寸/标定、关节状态等适配项为准，HTTP 202非预测成功。API normalized gripper 表示闭合度（0开1闭），本地模型0–1是opening，适配必须确认。

- [报告归档](../papers/versal_technical_report_202612.md)
- [代码与权重核查](../repos/versal.md)
- [wiki 实体](../../wiki/entities/paper-versal.md)
