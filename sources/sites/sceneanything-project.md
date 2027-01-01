# SceneAnything 官方项目与资产发布核查

- **原始项目页：** https://research.nvidia.com/labs/rtr/project/sceneanything/
- **全量展示与案例：** https://research.nvidia.com/labs/rtr/project/sceneanything/all_results/
- **Astra 6.3 同场对照：** https://research.nvidia.com/labs/rtr/project/sceneanything/astra63/
- **补充材料：** https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf
- **核查日期：** 2027-01-02（北京时间）。
- **核对范围：** 官网页面正文、展示目录、Sacred Heart Church案例九阶段文字及表格、Astra对照入口、下载链接和一个实际 Blender 文件。未逐个观看100个场景的视频或重跑渲染/智能体。
- **通读：** 已完成

## 发布状态与审计

- 官方全结果 HTML 有100个唯一 .blend 下载链接，项目首页12个。对9个链接 HEAD均200，例如 Ladakhi kitchen 7,619,831 B、Karlin church 11,137,294 B、Sacred Heart church 55,256,201 B、Prague 912,205,864 B。未逐个下载100个资产。官方素材部分视频有CC BY/SA来源署名；未在发布页核实统一 Blender 资产许可，不据“可下载”宣称商用开源。
- 作者 [临时展示仓](https://github.com/bowenxueai/SceneAnything) tree cec3ad7c8be4ba037503c11166b2ca8e572313f2 主要mp4/jpeg/webp/html/pdf，无Python或许可文件。未找到官方运行时 harness/训练源码；检索到 qio3/SceneAnything（自称非官方）与 HF yley/SceneAnything（非NVIDIA作者组织），不作为论文实现或官方数据许可。
- 实际从 [官方 kitchen .blend](https://research.nvidia.com/labs/rtr/project/sceneanything/blend/in_ladakhi_kitchen.blend) 下载7,619,831 B，SHA256 77461835d7040a8ab809e755f0055681f0ec0cdb8c7d3a7b45f52fea9f39728a。在 Blender 4.3.2 后台禁用自动执行，只读取，不保存/渲染。打开成功，但版本警告文件由新版Blender生成。结构：1 scene，431 objects（427 MESH、4 LIGHT），427 mesh datablocks、190材料、0 action；427/427 mesh含 sa_semantic_name、sa_semantic_id、sa_semantic_label 三项自定义属性。0 mesh带 rigid_body，0 constraints，active scene camera None。仅为一资产结构审计，非全场景物理验证或构建复现。
- Python独立fixture：默认LOD S1/S2/中位IoU边界命中L0/L1/L2、双侧符号检验5:0 p=.0625／6:0 p=.03125／8:0 p=.0078125／10:0 p=.001953125；六组座椅21+20+16+18+18+16=109，另6=115。非官方运行代码，仅算术和协议分支验证。

## Sacred Heart Church 原始案例

一段手机425帧、202度扫视，owner保留经校验的Lyra2相机；五作者分结构外壳、门窗、座椅、灯扇、装饰。座椅作者在长椅顶面采样亮暗峰值，6–10帧平均初估间距，再在71帧Mask2Former椅区拟合。右侧中殿21排、0.69m、IoU0.91；不是整座教堂只有21排。六区共109+角间6=115张椅，第一轮132对象，44帧整体椅区IoU0.77；被遮挡的东区16排为推断。第一版636对象，后续10次接受修订；最终8361个连通网格片段，作者支撑审计未见悬浮，不意味着所有几何、质量与接触均真实。官网展示的新视角露出未知部位只能做推断。

官网机器人应用示例局限：厨房积木质量/摩擦/连接均假设，健身器械关节手加，滑雪变形、拔草根/摆动、道路路线及雪参数等由作者另加；楼梯上的仿真策略仅针对测得踏步训练。未核实真机控制、真实物性或开放任务日志。

## Wiki

- [SceneAnything](../../wiki/entities/paper-sceneanything.md)
