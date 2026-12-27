# SuTaR：Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models

- **原文：** <https://arxiv.org/abs/2612.40558v1> · [全文 HTML](https://arxiv.org/html/2612.40558v1)
- **作者：** Bo Yin、Jingyun Chang、Yifan Chen、Kaiyou Song
- **机构：** Shiyue Technology、北京理工大学（Beijing Institute of Technology）
- **项目页：** <https://fccyin.github.io/sutar-project/>
- **代码：** <https://github.com/FCCYIN/SuTaR>
- **权重：** [SmolVLA](https://huggingface.co/FCCYIN/SuTaR-SmolVLA) · [GR00T](https://huggingface.co/FCCYIN/SuTaR-GR00T)
- **通读：** 已完成
- **核对范围：** arXiv v1（2026-12-24 UTC 提交）的正文 §§1–5、图 1–5、表 1–4、公式 1–21、Algorithm 1 和附录 A–D 的文本、图注及表格（HTML）；项目演示索引、官方仓库发布与 API 元数据另行核对。未逐条通读被引论文或观看全部演示视频。
- **入库日期：** 2026-12-27

## 原文方法摘录（中文归纳）

1. T3 冻结编码器为每个指端 RGB 触觉图输出一个全局 token。四个中间注入点让动作专家隐藏状态通过 cross-attention 查询触觉 tokens，池化触觉特征经 linear + sigmoid 产生标量门，将 gated residual 加回原隐藏状态；原速度读出不变。方法不是直接修改末端关节动作或学习另一个触觉动作专家。
2. 每次训练在相同观测、噪声、流时间下执行 native 和 modified 两次策略 forward。前者提供 flow-matching loss 和代理上下文；候选残差用固定矩阵将每个位置 32 维坐标映射至隐藏空间，按原残差 RMS（下限 0.001）缩放，每层 decoded RMS 约束半径 0.1。代理以冻结的原隐藏状态、归一化残差和原速度编码 context，再按四个注入点深度顺序用 FiLM 调制预测响应。零坐标预测值相减确保零扰动响应为零；12 步 Adam（0.05）搜索保留最低预测误差候选，20% 继续随机探索。
3. 5000 策略步 warm-up、至少 64 次代理更新后才启用残差目标。对有效且原误差大于零的样本，实际第二次 forward 的 masked velocity MSE 至少降低 20% 才接受。接受和拒绝的有效候选均训练代理；仅接受样本以 modified hidden state 和完整注入残差（原适配器在修改后输入的输出 + 搜索增量）为监督训练适配器；全 batch 分母、拒绝项为零。L_policy = L_fm + 0.1 L_rt，后项梯度仅至适配器，flow loss 仍训练已启用参数，代理用独立 AdamW（3e-4）。部署删除代理和搜索。
4. 附录 A 推导：最优条件期望的 MSE 差等于新增触觉引起的最优速度预测差平方；固定噪声动作与流时间 t 时，一步动作终点误差为 t² 倍速度误差。代理误差可颠倒小幅预测改善，因此必须用当前策略验证。与候选隐藏状态完全匹配、其他策略参数不变时可复现候选响应；20% MSE 接受阈值对应约 10.6% 原速度误差范数的充分近似拟合裕度，不是闭环成功保证或安全证明。

## 实验及边界

| UniVTAC（每项每方法 100 次） | Lift Bottle | Pull-out Key | Lift Can | Put Bottle in Shelf | Insert Hole | Insert Tube | 宏平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolVLA | 75 | 16 | 3 | 12 | 20 | 37 | 27.2% |
| TRA-S | 86 | 45 | 1 | 16 | 50 | 42 | 40.0% |
| SuTaR-S | 98 | 66 | 38 | 18 | 94 | 100 | 69.0% |
| GR00T | 82 | 23 | 23 | 29 | 38 | 89 | 47.3% |
| TRA-G | 92 | 32 | 38 | 35 | 72 | 92 | 60.2% |
| SuTaR-G | 100 | 55 | 43 | 36 | 98 | 100 | 72.0% |

每任务 50 条示范、20k 更新、batch 64、chunk 50；两个 backbone 同示范、观测及评测配方；主摄 RGB + 状态 + 指令，Lift Can/Insert Tube 加腕摄；7 个相对关节目标 + 1 个绝对夹爪命令。仿真每控制步查询新 chunk，使用重叠动作时间集成。插孔必须沿两种倾斜方向之一深入 4 cm，插管深入 3 cm；摆瓶与立罐的 300 动作预算仍可限制表现。六任务不是完整八项 UniVTAC；排除 Grasp Classify（接近饱和）和 Insert HDMI（示范先对齐）。表 1 带星号结果来自已发表工作，其余作者同配方评测，不能统称统一复现。

| 真机（每项每方法 25 次） | Bottle SR/CF | Peg SR/CF | Cable SR/CF | 总体 SR/CF |
|---|---|---|---|---|
| GR00T | 32% / 13 | 40% / 15 | 8% / 16 | 26.7% / 44 |
| TRA-G | 60% / 4 | 64% / 7 | 24% / 9 | 49.3% / 20 |
| SuTaR-G | 68% / 2 | 84% / 3 | 36% / 4 | 62.7% / 9 |

表 2 CF 为作者人工标注的接触相关动作错误的**失败试验子集**，每个失败试验最多计一次，不能等同总失败。SuTaR-G 47/75 成功。真机任务每个 40 例示范，动作块 50、先执行 30 个动作（30 Hz，1 s）再观察；单臂 UR 六关节配头/腕 RealSense，双臂 Tianji 7 DoF 各臂配头 RealSense、腕 Gemini 305；每臂 Xense 视触夹爪。真机输入为每指增强差分图，单臂 2、双臂 4 触觉 tokens。瓶随机初始位置；插杆（直径 23 mm、孔 25 mm、90 s 内深入 10 mm）及网线插接固定初始配置。

表 3：改为随机候选后仿真 SuTaR-S 44.0%、真机 SuTaR-G 52.0%；只保留残差代理上下文后 42.7% / 38.7%（网线 0%），完整模型 69.0% / 62.7%。仿真随机候选仍有策略验证，因此搜索和上下文不是单纯“加触觉”。真机仍存在误放、感知似无接触但实际持物、碰孔后的反复无效调整、双臂接头对齐失效；未来可纳入触觉历史和后续任务进展。作者结果，未独立训练或在真机复现。

- **对 wiki 的映射：** [SuTaR](../../wiki/entities/paper-sutar.md)
