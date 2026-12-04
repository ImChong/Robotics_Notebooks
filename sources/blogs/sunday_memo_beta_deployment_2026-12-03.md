# Bringing Intelligence Home: The Full Stack Behind Memo’s First Autonomous Deployments

- **类型：** blog（公司技术报告，不是同行评审论文）
- **作者与日期：** Sunday Team，2026-12-03。
- **原文：** [Memo 家庭 Beta 技术报告](https://www.sunday.ai/blog/beta) · [Beta Program 与 FAQ](https://www.sunday.ai/beta-program) · [ACT-2 七月预览归档](sunday_act2_preview.md)。
- **核对范围：** 完整博客，包括家庭试点、交互反馈、评估体系、硬件验证、报名入口；另读 ACT-2 预览和 Beta Program 公开 FAQ，未提交报名。
- **通读：** 已完成

## 核心证据

1. **部署口径：** 团队报告 20 户、121 次叠衣任务、1,860 件衣服，总任务时间 99.8% 未受遥操作控制；其余 0.2% 涉及接管，干预平均少于 3 分钟。不是 99.8% 任务成功，也不是 99.8% 的任务完全无接管。**对 wiki 的映射：** [Memo 家庭 Beta](../../wiki/entities/sunday-memo-home-beta.md)。
2. **部署不做每户后训练：** 同一 ACT-2 以家庭分类偏好为输入，无需每户更新权重；试点过程中仍有根据反馈做的集中迭代和 OTA，平均每周两次。**对 wiki 的映射：** [ACT-2](../../wiki/entities/sunday-robotics-act2.md)。
3. **可靠性验证：** 部署前报告 4,400+ 小时真机评估、2,000+ 件不同衣物；评估分训练指标与仿真、定向验证、整机耐久三层。A/A 用于刻画机器人、环境与操作员方差，再辅助 A/B；每台 Memo 部署前完成约 50 小时硬件测试。**对 wiki 的映射：** [基准评测](../../wiki/methods/ai-benchmark-evaluation.md)。
4. **开放边界：** Beta FAQ 说明首轮聚焦洗衣后的折叠和分类，开放的是报名，不是一般销售、权重下载或开源。报告无独立审计或逐户原始日志；未见可下载的训练代码、权重、试点数据。**对 wiki 的映射：** [Memo Beta 局限](../../wiki/entities/sunday-memo-home-beta.md#局限与风险)。
