# MoRA-World: A World Robots Can Practice In

- **类型：** paper
- **作者：** Ye Fang、Shuai Yang、Xin Ma、Yixuan Li、Dongzhou Cheng、Gengxiong Zhuang、Weizhi Xue、Taoran Yi、Owen Cheng、Xingwu Zhang 等28位 Morphi World Model Team 作者，Tong Wu项目负责人。
- **原文：** <https://arxiv.org/abs/2612.40964>
- **版本：** [v1 HTML](https://arxiv.org/html/2612.40964v1)（2026-12-24 UTC）
- **项目页：** <https://morphi-ai.github.io/world-engine/>
- **代码：** <https://github.com/morphi-ai/MoRA-World>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** v1 HTML §§1–10、贡献者、附录A–C、表1–16、图1–27图题、公式1–13、Algorithm 1；官方站静态文本、代码/训练文档和模型文件目录；未逐图核对图像像素或全量试验录像，未运行模型或实机。
- **对应详情：** [MoRA-World](../../wiki/entities/mora-world.md)

## 证据与条件

- 90% video-disjoint 训练池5174.9h / 8,106,967个73帧窗，全集521,950 eligible episodes（训练约470k），保留574.9h/900,769窗；8源涵盖7机器人平台（5真2仿）和人手，真49.1%、仿36.3%、人手14.6%；395h/29k白模、583.8h/70,675 revisit、134.93h/42,005失败探索可与原数据重叠，不可简单相加。严格非成功29,090/90.88h；原始训练数据未随代码发布。
- 20维相机坐标相邻帧动作：每侧3相对平移、6D相对旋转前两列、下一帧夹爪开度。未使用相机运动补偿，摄像机运动单独用Camera PRoPE；单臂无效通道zero及mask。Stage2平移std3.171mm/frame，0.951m/s筛选用于mobile/revisit而非Stage1。
- H3 33B 冻结50块、宽5376、56头128D；24通道VAE16×空间、(1,4,4,4,4)时序组，17帧→5 latent，20 latent近期=68帧。LoRA2.08B+Action AdaLN0.51B；96D MM-RoPE+32D Camera PRoPE无需新增可学习参数；参考/目标同位姿patch。三视图head576×640、wrists288×384各，T型576个patch/latent省72个空位11.1%。
- L1投影夹爪；L2白模臂；L3加运动物体；L4全场。白模生成以任务为单位coding agent建规则并5 episode人工pilot，臂精度≥.85，local IoU≥.6，median偏移≤15px，夹爪gap≤3mm、penetration≤2mm，物体IoU最差10%≥.3及≤20px偏移；每任务agent成本L1 0/L2约19M/L3 91M/L4 153M tokens，不含公共标定和批量渲染。
- Frustum retrieval: 近期缓存及永久首块，记忆每次取0–5，起中终3query，5×7×5体积均匀点在0.1–5m；overlap低于5%三query均排除，覆盖边际+0.25overlap−0.05距离−0.20冗余+0.05 exp(-age/30s)，旧物体可能移动，非显式物体状态。重访数据至少85帧away、非一开始可见，不用GT depth判定；历史图不能证明动态物体持续状态。
- A表训练39.5k预训73帧、13.3k多视158帧、7k causal、memory2.4k+2k、DMD/SGF500–700 outer约99–139 student updates；A100 BF16。阶段2与3分支，4/5从3独立扩展；SGF两次pass使后来loss通过KV训练历史写入。9块83条held-out，SGF4step PSNR19.24/LPIPS.249/FID39.16/FVD293.0，DMD4step 19.10/.255/43.58/316.0；30step teacher19.06/.248/38.32/256.9；仅把普通causal 30→4步使FVD292.8→436.7。
- 两张Blackwell：17帧单视图replay TAEH3 p50 253.7ms/p95 255.3ms=67fps，原VAE BF16 511.5ms=33.2fps；45fps live试验controller→VR p50 663/p95 669ms，部署24fps每chunk约0.71s。三视图DMD标准27.79、加速48.23fps（仅首块4步，后3步，近期1块/回忆1），400/400编码间隔满足45fps；来自10个训练候选clip非完整实时硬件闭环；播放率/吞吐/延迟分列。
- 100 ManipArena holdout（80瓶、20餐具，158帧20fps）PSNR18.74、SSIM.7374、LPIPS.2340、FID30.93、FVD197.53；各基线原生输入不同，BWM 28.83%平移裁剪。TriWorldBench val100 56.92 vs OpenDW55.44；后者tri-view/task/motion子项更高；WorldOracle local20 validation与certified80 test分裂，且在同20上选overlap，不直接做榜单优劣。SANA 160条，memory on/off简单rotation37.49°/52.73°，困难52.25°/63.31°；自建104操作clip 13.82°/28.57°；Pi3X位姿每四帧估计并Umeyama相似对齐，visual memory定性。
- OMP：单示范→可执行接触程序→50候选布局/可行IK+清障→PhysX 4ms 250Hz / 50Hz关节命令（decimation5），两次独立新初始化执行通过后渲染L4。47帧初始化插值及padding N满足(N−5)%17=0，prefix末IoU≥.97，裁去后对齐14维机器人state/action与3RGB，用LeRobot核验。几何轮廓对齐14 visible object-view pairs轮廓7.97→4.55px、IoU .626→.773，仅参考布局。
- 五任务各10试验；桌面YAM 25 real vs25 OMP/任务，混合25+25果10/10、瓶8/10；drawer额外9纠错 OMP 8/10 vs real4/10；mobile π0.5基座132h，另42/90 OMP轨迹独立全参微调5000/10000steps，batch32，50-action horizon，延迟均匀0–12；不空桶拾起1→9/10、投放0→6/10，倒桶拾起0→7/10、完成0→4/10。作者五任务均值18→66%，非全任务100%成功或从零训练。
- 独立评估：60桌面+27移动paired=87组、10条件的成功率 Pearson .980/MAE3.7pp（桌面.981/3.3、移动.980/4.2）；不是87逐次样本相关/同任务多策略排序，后者作者列未来工作。OOD瓶75%仿真 vs91.7%真机；视觉模型不是接触力测量。
