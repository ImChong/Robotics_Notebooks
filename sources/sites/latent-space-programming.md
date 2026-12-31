# Latent Space Programming（CMU，2026-12-29）

- **类型：** 作者技术博客 / 项目主页；完整论文待发布
- **作者：** Shantanu Jaiswal、Anurag Bagchi、Martial Hebert、Deepak Pathak（Carnegie Mellon University）
- **原文：** <https://latent-space-programming.github.io/>
- **作者发布帖：** <https://x.com/deepakpathak/status/2138320054005686614>
- **公开文本读取副本：** <https://api.fxtwitter.com/deepakpathak/status/2138320054005686614>
- **日期：** 2026-12-29；核对日期 2026-12-31
- **核对范围：** 直接获取完整官方 HTML，通读 01–09 节、表格、图示说明、可切换示例文字及参考文献；核对 Deepak Pathak 原帖完整文字及网站仓库树。未逐帧审核所有媒体、未运行推理或复现评测，也未通读逐篇外部引文。项目页所示 Full paper: To be released soon，因此不视为已发表或已通读学术论文。
- **通读：** 已完成
- **公开状态：** 网页、视觉例子和媒体公开；[网页仓库](../repos/latent-space-programming-website.md) 未发现可运行的潜状态编程框架、训练/推理入口、完整技术论文或模型权重；冻结底座模型独立发布。
- **wiki 映射：** [Latent Space Programming](../../wiki/entities/latent-space-programming.md)

## 机制与证据

将通用 LLM 作为推理期程序编写者，读取并修改冻结生成模型的中间表示（例如编码特征、去噪潜变量或注意力），运行、评估输出再改程序。主要技能族为特征传输、局部去噪、注意力引导、潜变量细化、场景记忆、样本复用和运动规划。长视频通过持久场景记录与历史干净潜变量维持局部一致性，局部失败只重生成受影响区域。它与 [Sparks of Weight-Space Programming](../blogs/weight_space_programming.md) 的参数编辑区别在于持久权重固定。

| 官方网页指标 | 冻结底座 | LSP Sol / Astra 或所示配置 |
| --- | ---: | ---: |
| Physics-IQ Verified 图生视频 | 39.8% | 61.1% / 64.9% |
| Physics-IQ Verified 视频生视频 | 47.9% | 68.4% / 72.2% |
| World Models' Last Exam Physics | 54.9% | 70.2% / 70.5% |
| IVEBench Short / Long | 0.698 / 0.703 | 0.733 / 0.756 |
| AudioTime count error / duration error | 0.735 / 1.181 s | 0.453 / 0.784 s |
| AudioTime timing F1 | 81.08% | 88.41% |
| DynaCell 核 mask mAP（100 iPSC test fields） | 0.611 | 0.707（外部程序 0.676，同推理预算） |
| ImgEdit Basic overall | 原生编辑器 4.28 | LSP 4.19；Action 3.52→4.42 |

Physics-IQ 对比 MiniMax-H3；Sol 6.2/Astra 6.3 high reasoning，最多 5 次程序迭代；此前最佳基线使用 8 个候选选优（网页明确写明基线增强细节），不等于等计算成本。IVEBench 和图像编辑是生成评测，不是物理动力学验证。DynaCell 每类 10 个训练、6 个额外训练字段选程序、100 测试字段冻结运行；核程序跨其他组织时 297/300 SI-SSIM 改善，但部分纹理指标降低。蛋白开合案例固定权重/种子，三个候选先盲选再比结构；TM-score 不证明物理稳定性。

## 机器人策略模拟配对

原文 §6.4 在**仿真**中使用同一初态及指令配对运行（包装任务明确 LSP 指定顺序及检查停止，基线用文本顺序）。

| 模型与目标 | 基线 | LSP |
| --- | ---: | ---: |
| GR00T N1.6 放杯入抽屉并关闭 | 22/400 | 57/400 |
| GR00T N1.6 目标盘 | 32/200 | 54/200 |
| π0.5 LIBERO 按顺序装两罐 | 0/44 | 44/44 |
| π0.5 LIBERO-90 未见顶抽屉 | 1/44 | 32/44 |

基线与 LSP 输入表达不同，程序额外获得任务目标、工具与约束，不能简单归为冻结动作头的公平消融。没有部署频率、真机任务成功率、长期可靠性或完整实验代码。原帖重点 39.8%→64.9% 是视频物理一致性，不是机器人真实成功率。

## 其他证据边界

16 张手机照片的交互场景、机器人注射器视频增广等是合成视频或交互展示，非可独立证明几何、接触、物理参数正确的仿真资产；URDF 限位引导视频不等于验证下游控制动作标签。文章明确展示人类能发现模型漏检的瑕疵、画面运动形变等限制，并提出将潜程序蒸馏成技能库的未来方向。

