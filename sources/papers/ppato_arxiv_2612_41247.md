# PPATO: Whole-Body Trajectory Optimization with a Tracking-Policy Prior for Humanoid-Object Interaction

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.41247
- **全文：** https://arxiv.org/html/2612.41247v1
- **版本：** v1，2026-12-24
- **机构：** ELLIS Institute Tübingen、Max Planck Institute for Intelligent Systems、Tübingen AI Center、University of Tübingen
- **作者：** Wenxuan Ma、Jens Beißwenger、Anna Manasyan、Georg Martius、Wieland Brendel
- **核对范围：** 10页正式 arXiv PDF 对照 HTML，完整读 §§1–7、算法1、6张结果表、2主图图注及致谢；参考目录24条（计数）；原文 §5.1 引用各方法 PD gains / time steps 的 Appendix，但 PDF / HTML 无附录，官方 source tar 的 main.tex 将 appendix 注释且未打包 sections/appendix.tex。必要复现参数缺失，未找到作者独立代码/权重/项目页。
- **通读：** 未完成
- **入库日期：** 2026-12-26
- **映射：** [PPATO](../../wiki/entities/paper-ppato.md)

## 方法
- 人体 motion capture → 运动学重定向（OMOMO OmniRetarget、HiPHI GMR）→ 参考关节位置/物体姿态；MuJoCo Warp 29DoF G1 rigid rubber hands，PD position targets。离线优化 $u_t=clamp(\pi(o_t,g_t)+\delta_t)$，冻结 object-free BONES-SEED SuperMimic（也测 SONIC、∇-PO），观测关节历史、base angular velocity、gravity、历史 actions 和 upcoming reference。每个并行 rollout 内重新执行闭环 prior。
- 搜索 residual 的关节维度仍为29，腰/腿15关节初始 std .1→.03rad，上臂/肘 .08→.20rad、bound .6→1.5rad，非删去维度。关节空间 residual 由 CEM 拟合、不是训练残差网络。
- 目标：64 object surface points 误差、参考 contact 手在物体坐标系中关键点误差、11 body points（pelvis/torso/knees/feet/elbows）及 hand 误差、饱和接触力奖励、归一化残差幅度及相邻 knot 平滑，末步 λ=5。
- N512, I8, elites32, H10 knots×0.1s=1s、50 control steps（可推50Hz），commit 1 knot 0.1s；sample clipped，保留 mean 与历史最优方案、std floor 0.1*initial，下一窗口 shift 最优序列、末尾复用。仿真物理步长/gains 附录缺失，不猜测。
- 产出每 clip 状态和残差轨迹，不能直接迁移未见物体。下游独立 PPO 学8条 box clips，proprioception/current reference/object pose/error torso frame，输出 reference joint angles + scaled action，critic 额外 object velocities/hand force；每 episode 采样 clip/frame，失败帧优先，质量/摩擦随机化及推扰。

## 结果与协议
- 单随机种子，clip 成功为平均物体姿态误差在10cm/25°，不单独计 fall；OMOMO 312 大箱 clip（约6s），DynaRetarget作者重实现，82.7→87.2%、median object 3.9cm/8.7°→1.6cm/4.0°，MPKPE 5.9→3.5cm。SPIDER 75 clip 子集 stiff72.0%、realistic5.3%、PPATO84.0%；stiff违反硬件扭矩阈值不代表真实可部署。HiPHI 40物体77 clips 前20s，46.7→53.2%，median object6.5cm/15.5°→4.4cm/7.6°；掉落导致 PPATO mean position47.2cm vs DynaRetarget32.9cm，median 更好并不代表尾部更好。
- Table2 77 clips 中 PPATO41成功；部分静止也能达标，所以 post-hoc 更严格5cm/15°及排除静止可通过后66 clips：29 vs17，非预注册评测。Table 3 GRASP样本很少，不可泛化排名。
- Table4 无 prior 59.9%/48 falls；prior only ≤2.2%；SONIC/SuperMimic/∇-PO+residual 88.5/88.5/90.1%，皆0 falls。Table4 的88.5 与 Table1 的87.2不同配置结果，论文未详细说明差异，不强行合并。
- H100 每秒动作：16 clips timing，顺序24.8s vs DynaRetarget34.5s（1.4×），十片段并行7.0s（4.9×但 batching不同），256×8 4.9s、512×4 3.6s；这是离线数据优化，非在线50Hz推理性能。Table6误差为75-clip子集平均。
- PPO 单训练种子，每 clip 1024 episodes，成功为无 termination 且全时间 object ≤25cm/0.8rad；多clip同一 policy own reference 89.1±11.2% vs DynaRetarget81.2±22.5% vs kinematic55.2±37.4%；用原 kinematic reference 公平对齐则86.3±17.0/65.9±35.4/55.2±37.4%。标准差跨8 clips非种子。
- 未评真机；小曲面瓶、桶、球未成功，刚性橡胶手和碰撞体近似、丢失抓取后恢复困难；训练规模8 clip，非通用物体操作。

## 当前缺口
全文正文已经核读，缺 §5.1 参数附录，source tar 明确未包含；没有找到官方可运行实现与已训练权重，暂不声明可复现，需后续补齐。
