# Proxy2Policy：用单张图像的代理场景合成机器人示范

- **原题：** From a Single Image to Robot Policies via a Proxy Scene
- **作者：** Aoxiang Gu、Wenlong Dong、Chao Tang、Dehao Huang、Guangcheng Chen、Zhitian Chen、Yanci Wen、Bolin Zou、Hong Zhang
- **机构：** 南方科技大学、Samsung Robotics eXperience（三星机器人研究团队）
- **来源：** [摘要](https://arxiv.org/abs/2612.00289v1) · [HTML](https://arxiv.org/html/2612.00289v1) · [PDF](https://arxiv.org/pdf/2612.00289v1)
- **发布时间：** 2026-11-30（arXiv v1）
- **入库日期：** 2026-12-06
- **核对范围：** 通读正文 §1–5 和附录 A–F；核对算法 1–3、两类物理/视觉目标、表 1–7、真机抽屉半分规则、视频生成成本和野外扩展。
- **通读：** 已完成
- **Wiki：** [Proxy2Policy](../../wiki/entities/paper-proxy2policy.md)

## 入库核对

四项仿真任务平均开环回放 99.0%，单视图基线最高 64.5%；固定动作及前景只换腕视角背景时，仿真闭环 π0.5 为 78.5%，GR00T N1.7 为 69.5%（比相应最好基线 +37.0/+46.5 个百分点）。AgileX Piper 四项实物任务每项 20 回合，由单帧为每项合成 100 条示范，平均得分 73.8% 对最佳基线 42.5%；抽屉任务放胶带但未关抽屉为 0.5 分，不能换算成 59 次完整成功。

主结果针对指定刚体/机构及标定设置；透明、可变形物体仍待验证。单 RGB 和移动操作是附录扩展案例，不能等同主表真机定量。未确认项目独立代码、策略或完整数据发布；公开上游模型并非项目发行。
