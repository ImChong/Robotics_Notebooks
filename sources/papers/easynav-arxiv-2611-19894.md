# EasyNav: A Modular Architecture for Real-Time Navigation Across Heterogeneous Robot Environments

- **论文：** https://arxiv.org/abs/2611.19894v1 · [PDF](https://arxiv.org/pdf/2611.19894v1)
- **作者与机构：** Francisco Martín Rico、Francisco Miguel Moreno、Juan Sebastián Cely Gutiérrez、Esther Aguado、Miguel Ángel De Miguel Paraíso、José Miguel Guerrero；Intelligent Robotics Lab, Universidad Rey Juan Carlos, Spain。
- **日期：** v1 2026-11-15；预印本。
- **项目：** https://easynavigation.github.io/ · **代码：** https://github.com/EasyNavigation/EasyNavigation
- **核对范围：** v1 全 9 页 §I–VI、Algorithm 1、图1–4说明、表I–III及参考文献目录；无独立附录，未逐张检查图像视觉细节。最新实现另见源码归档。
- **通读：** 已完成

## 技术与实验依据

- §III 将导航状态抽象为 $e=(k,v,t,f)$：含键、类型值、数据有效时刻和坐标系。组件声明依赖键 R 与产出键 W，消费者只能读 R、生产者只能写 W；要求每个需要的键均有活动组件生产。论文实现通过插件规格文档声明，组装时自动验证仍为未来工作。不同表示可共存，不意味着任意插件可互换。
- §III-E/IV-A 时间、帧一致是逐条状态属性：有效时刻不同于计算或发布时间；锁保护单键，跨键读取并非原子快照；跨线程读用安全 copy，同线程可用 reference。REP-105 TF 通过 RTTFBuffer 集中管理；内部 TF 直接插入，外部监听独立 RT 线程。当前实现与实验版本差异另见源码。
- §IV-C 场景用单进程、两个导航循环及独立 TF 线程，高优先级 FIFO（通常80）/PREEMPT_RT。Algorithm 1 RT 路径 sensors→localizer→controller，可由新感知或定位更新覆盖 nominal rate gate；非RT为感知、定位、地图、目标、规划，目标更新触发重规划。不能把配置频率、实际指令发布和新计算频率混为一谈。
- §V 论文比较 EasyNav **0.4.0** vs Nav2 **1.3.12**，Jazzy + Fast DDS（室外另有 Zenoh bridge）。室内 TurtleBot4 Raspberry Pi 4，10 次/框架约9 min/次；室外 Summit XL i7-10700 Docker固定4核，单个2.75km连续试验/框架，资源统计是同一次运行中的样本级变动。两环境均 costmap；异构 NavMap 集成仅定性。
- 反应时延定义：scan-mode bridge 注入固定阻塞测距值被导航栈接收的时刻至首条满足停速阈值的 cmd_vel；每框架/平台20次独立实验，不等于从真实物体首次出现到物理完全停车，也不等于急停时延。
- 表III 室内 CPU 24.38±1.35% vs36.01±1.81%，内存115.83±0.60 vs189.96±0.65MB，命令发布49.41±0.71 vs18.11±0.87 Hz，新控制更新23.02±3.03 vs16.23±1.92 Hz，距离142.23±0.67 vs132.09±0.44 m，未观察到碰撞。室外 CPU 20.23±1.03% vs37.64±5.51%，内存93.83±0.04 vs249.70±0.39MB，发布59.92±0.34 vs59.97±0.25Hz，新控制更新59.92±0.34 vs33.14±20.58Hz，两者距离2.75km。
- 反应时延室内32.97±7.20 vs377.19±80.16ms；室外7.86±1.94 vs70.68±16.66ms。由表中均值独立复算延迟比377.19/32.97=11.4404、70.68/7.86=8.9924；相对降低91.259%、88.879%，非硬实时上界。原表以 EasyNav/Nav2 顺序汇报。室内裁剪非必要 Nav2 节点、增加心跳间隔0.1→0.5s，延迟实验0.65s；EasyNav 室内定位2Hz匹配 Nav2，室外按60Hz RT/5Hz非RT协调设置。无感知触发单独消融，表示共存尚无定量实验，不能泛化为所有工况或安全认证。
- 本次仅读论文、当前源码与技术文档，复算表格未独立复现真实机器人或实际 ROS 节点。对应 [源码归档](../repos/easynav.md)、[知识节点](../../wiki/entities/paper-easynav.md)。
