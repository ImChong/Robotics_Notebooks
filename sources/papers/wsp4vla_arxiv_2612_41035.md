# WSP4VLA: Cross-Task Generalization in Weight Space Programming for Vision-Language-Action Models

- **类型：** paper / preprint
- **作者：** Hankyeol Kim、Jinwoo Park、Woojun Lee、Jaeik Park、Pilsung Kang（通讯作者）
- **机构：** 首尔大学（Seoul National University）DSBA Lab
- **原文：** [arXiv:2612.41035v1](https://arxiv.org/abs/2612.41035v1) · [PDF](https://arxiv.org/pdf/2612.41035v1)，2026-12-24
- **项目：** https://dsba-lab.github.io/WSP4VLA/
- **代码：** https://github.com/DSBA-Lab/WSP4VLA
- **核对范围：** 2026-12-28 通读 v1 PDF 20 页（摘要、§1–7、公式1–7、图1–5、表1–12、参考文献及附录 A–D）。PDF SHA256 0aa33b31f831126441b66b38ca022ed35be277ee081a9b2781d1096fc1cc8b8a。打开项目页阅读全文，并检查官方固定提交 d3696207de5e49d9a8e63f15f443beb96e433306 的 README、编辑/模型适配器/图像处理、仿真采集与拟合入口、结果脚本及公开 CSV；运行结果表复算通过，未运行模型或真机。
- **通读：** 已完成

## 核心机制

GPT-6.3-Astra 六次开发会话中，作者在测试转移前选第一会话首个可用候选；提示已包含另一问题的正则最小二乘示例，并允许访问权重、同状态双视图、三任务结果。只改变视觉投影 W（SmolVLA 960×12288；X-VLA 1024×2048），其他权重固定。同一物理状态 clean 特征 C 与变化 X 按图像网格位置匹配，并非按物体对应。R=(C−X)Wᵀ。保护 K 含 clean、LIBERO 腕相机与额外54条参考观测；q 为每 clean 帧的变化副本数。最小化 ||XΔᵀ−R||²/q+2||KΔᵀ||²+λ||Δ||²，λ 为变化输入与额外场景特征行范数中位数平方，参考计 q 次。Cholesky 解 HΔᵀ=XᵀR/q，H=XᵀX/q+2KᵀK+λI。池化足够统计量而非平均独立解。无需专家动作标签或梯度，但仍须配对校准和独立验证。

## 实验条件与结果

- §5.1：12 LIBERO 任务、四角度 ±20/35°、96条轨迹 767对校准图；新初态10×2噪声种子，每个方法960轮旋转、240轮 clean。基线572/960，直接移植三任务更新557/960，角度匹配跨任务527/960，重跑程序746/960，修改惩罚755/960。对应18.1pp提升，配对95% CI [8.0,27.4]；12任务中三个 Object 任务贡献131/189净改善（对 source edit），去掉后仅8.1pp。
- §5.2–5.3：X-VLA LIBERO-90 32任务×8对（256）拟合同一 blur 更新，64轮基线8、独立编辑44、联合50；+9.4pp CI [−4.7,23.4]。另16任务32轮原始 blur0/32、clean32/32，联合21/32及32/32，13/16任务提升；5个非共享场景任务5/10恢复。Meta-World 16任务125帧250对 shadow+occlusion，96轮20→46独立/29联合，联合比独立−17.7pp CI [−28.1,−8.3]；扩大评估192轮33/85/71。18个其他任务反例108轮4→3。
- 表4/10：每个已知变化独立 joint edit，8种设置7改善，3同时退化 clean；X-VLA translation 13→15/32、clean32→32，取消保护后29/32却仅10/32 clean（同时成功9）；图像预处理30/32却仅6 clean。SmolVLA translation14→8/32（CI [−34.4,−3.1]）；Meta-World shadow clean总数24不变但仅18原成功被保留。故总成功率不能替代同初态 recovery/retention。各设置共享任务/初态不可视为独立。
- §5.5：八其他任务校准一个多扰动更新，X-VLA 130→146/192，分变化143；clean62→61/64；Meta-World 20→23/96，分变化24，clean31→24/48。两个策略选择结果 CI 不支持明确优势。
- 附录 A：固定图像和正则，mean reference 平均目标，mean residual 保留原变化图像的帧间差异；匹配与打乱比较混杂错误目标的代价。旋转144轮两个 shuffle 83/90、mean reference101、matched117；任务特定 blur 35→44/64（相对 mean residual）。附录 B 使用20,000次配对 bootstrap（按任务/初始状态聚类，角度+seed绑定），未涵盖会话/选题不确定性。附录 C 首候选及单精度求解半精度保存；附录 D 固定 checkpoint 和动作 horizon（预测/执行50/10，10/5，30/30，50/50），种子与像素扰动控制。
- 局限：单一编辑程序、仅仿真恢复已有技能，未比较完整微调成本、连续编辑稳定性、真机同状态采集；“无校准图”不代表预训练未见任务。结果作者报告；公开表复算不等于闭环复现。

## 对 wiki 的映射
- [WSP4VLA](../../wiki/entities/paper-wsp4vla.md)
