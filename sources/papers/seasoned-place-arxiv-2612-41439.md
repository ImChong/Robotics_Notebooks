# Seasoned Place: Benchmarking Spatial Understanding for Seasoned Robots

- **原文：** https://arxiv.org/abs/2612.41439v1 · [PDF](https://arxiv.org/pdf/2612.41439v1)
- **作者：** Jonguk Cheon、Jeonghwa Heo（共同一作）、Seokjin Park、Yeonsoo Park、Gyeongrak Choe、H. Jin Kim、Youngseok Jang（项目负责人、通讯作者），首尔大学（Seoul National University）与韩国科学技术院（KAIST）。
- **版本：** arXiv v1，2026-12-24，81 页。
- **核对范围：** 2026-12-28 阅读 PDF 正文 §1–6、扩展相关工作 A、数据集 B、任务与评估 C、Preseasoned-SLAM 技术 D、基线实现 E、补充结果 F、未来工作 G（含表及图注）；独立核查官方项目页、已实际公开的代码与数据入口。未对图片逐像素检查或重跑作者全套实验。
- **通读：** 已完成
- **项目页：** https://seasoned-place.github.io/
- **代码：** https://github.com/JeonghwaHeo/seasoned-place （评估）；https://github.com/tentothepowerof3/preseasoned_slam （CT1/CT2 参考系统）
- **数据集：** https://huggingface.co/datasets/Y-Jang/seasoned-place

## 方法与原文证据

- §3、B.1：办公室 55 m²、6 周 119 sessions（101 历史/18 测试）、251 实例；会议室 68 m²、11 周 61 sessions（52/9）、111 实例；15 类事件与 5,477 个实例变化记录（2,969+2,508，包含轻微移动、状态变化等，不全是大型位姿变化）。采集按脚本复演生活/办公活动，不是连续自然生活记录。会议室有其他未完整跟踪的使用。
- §3.1、B.2：手持 D455 1280×720/30 Hz（发布经校正裁到1270×715）、OS1-64 64×1024/10 Hz，两套 IMU，统一时钟。D455 陀螺仪400 Hz、加速度计200 Hz；Ouster IMU 100 Hz。SEMI 覆盖变化物、SPARSE 单次巡回路线，359 公开采集（其中办公室 seed 仅 SPARSE），约605K RGB-D帧、201K LiDAR扫描、5.6小时录制；DENSE 为构建真值单独采集、不发布。
- §3.1、B.3：GLIM、视觉/LiDAR回环、GICP、ORB-SLAM3、因子图融合得到共同房间坐标系轨迹（无动捕仪）；留出 LiDAR 点至地图 RMS 中位数11.4–12.1mm，静态标定板参考10.8mm。独立拍摄的实例经 SAM3、RGB-D fusion、ShapeR 补全；暗/反光物体用姿态条件 Depth Anything 3，遮挡或不可观测物体按规则标注；部分用盒体/模板。留出轮廓 IoU 中位数办公室0.91、会议室0.87，点到网格2.7/2.6mm。变动物体留出深度残差11.8/12.2mm；不是动捕绝对位姿误差。生成背面并非传感器实测。
- §3.2、C：两类 CT 独立输入单次或两次 session，75 CT1 sessions + 75 CT2 pairs。三类 ST 使用截至前一时刻 p 的历史，42对（ID 18、OOD 24）；OOD 重配历史中不同事件的时间戳并按天/周偏移，保持原地图/事件/历史不变；并非跨房间/未知活动的普适 OOD。所有 ST 实验使用真值历史，ST2 部分当前图和 ST3 当前图也是真值；ST1 当前图由参考系统用 GT trajectory 构建。由此分离构建历史和利用历史的误差，未证明端到端自主机器人能力。
- CT1：相机轨迹及语义实例图；SLAM 在线/离线自己估计或输入提供的 ORB-SLAM3，mapping 使用 GT trajectory。3D instance F1 类别无关、IoU 0.25/0.50，轨迹 APE/RPE；失败记为空图且轨迹错误统计另行剔除。
- CT2：实例匹配、add/remove/move、6DoF 变化；移动阈值平移≥10cm或旋转≥10°，motion @10/@20 则同时要求正确关联及平移和旋转误差都在阈值内；仅评分可见表面、不可区分实例组内可交换，未评分显隐状态变化。ST1 评估历史 ID 一致的当前地图；ST2 仅对已知而当前未见对象的受体/容器或 absent 评分，真正首次出现的实例不在 query 中；ST3 推理事件类型列表，但除首项外仅集合评分，不评发生顺序和重复次数。
- §4、D：Preseasoned-SLAM CT1 用 YOLOE（2,042 类固定词汇）、DeDoDe、DINOv3、SigLIP 2、RGB-D 2.5cm 体素建立实例地图；常速预测→PnP RANSAC→深度/特征细化、局部空间和描述子/点重叠关联，关键帧联合 BA 梯度优化/回环修正/实例合并。CT2 重建5mm 密集实例云及 DINOv3 ViT-L patch/crop 特征，Tukey 点到面ICP粗细尺度对齐，局部重叠匹配后全局外观匹配（深度存在性拒绝错误搬迁），RANSAC/多初值 ICP运动假设、重叠增益检验，按重叠/外观/自由空间违背排名估计移动；未匹配视为增加/删除，未输出状态变化；关联调参使用 CT 测试之外7个办公室 sessions 的21对。
- §5、E、F：CT1 在线/离线/GT mapping 双场景最高表2实例 F1@0.25；含额外基线的表19共12列中11列领先，会议室在线 @0.50 Boxer 0.396 > 0.370。自估轨迹办公室在线/离线 APE 3.77/3.99cm，比ORB-SLAM3 3.69/3.63cm差；会议室5.97/5.00cm较8.58/9.16cm优，失败0。LiDAR+IMU Voxel-SLAM APE 1.56/1.00cm，但参考轨迹同源且已逼近参照噪声。ScanNet++、Replica各两场景仅迁移指示，不是大规模通用排名。
- CT2 表3、21：matching F1办公室0.668、会议室0.533，全部变化分类正确率51.0/54.0%，motion @10 43.5/33.6%；对实际运动定位仍弱。
- ST1 表4：ID 变化分类33.5→62.3→62.3%，OOD 29.4→46.8→59.5%。ST2 表5：GPT-6.1 Sol 低推理预算每 pair/条件1次调用；ID受体正确率79.4→89.0→89.0%，OOD47.7→39.5→79.9%；OOD +time+events moved 正确率71.2%，变化检测 F1 88.9%，STOT +events受体正确率57.8%。ST3 表6：ID时间槽多数 F1 92.6%；OOD时间槽多数26.4%，LLM+time+events 87.4% 事件集合 F1、62.5% exact、95.8% top-1；此处事件只给历史，不给当前目标。三组输入分别 history、+time、+time+events；不能把整个 benchmark 误称为 LLM 任务成功率。STOT/PredictiveGraphs 三种随机种子平均，其余单次。在线比较共 8 CPU 核（16线程）AMD Threadripper 3960X + RTX A5000 一张，基线与 ORB-SLAM3 共用。
- §G：Preseasoned-SLAM 当前无历史/事件输入，作者将探索真实机器人在线重访、更多家庭场景及 real-to-sim 更完整基准；这些是未来工作。

## 公开性更新（2026-12-28）

PDF B.4、C、G 使用将来时；实际官方项目入口现有 [数据](../datasets/seasoned-place.md)、[两份代码仓](../repos/seasoned-place.md)；此处不沿用原文未来时误判。数据 CC BY-NC-SA 4.0，代码 MIT 但模型/第三方依赖各自许可。
