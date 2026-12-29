# SuperSafe 官方仓库

- **链接：** https://github.com/HybridRobotics/supersafe/tree/efcdc850bf0e3d49d1e156bb80fad1ced7fc01af
- **许可：** Apache-2.0，NOTICE列出SuperMimic等上游；LAFAN1数据CC BY-NC-ND 4.0。
- **核对范围：** README、NOTICE、pyproject、configs/lafan_inplace16.txt、docs/deploy.md、epigraph rootfind/returns 和 deploy/exporter核心路径。未安装依赖和运行仿真/ONNX/真机。
- **通读：** 已完成

Python3.13、torch 2.14–2.15，SuperMimic d4216375e0e02a56ccb8689c49e39ea08aae7651 和 mjlab_research 379c55e88b1dec73f93943e524a879b2ebbf45c5。训练/蒸馏/评估/ONNX导出入口均在，未见直接发布的训练权重或ONNX文件。代码rootfind先扫描网格再二分，处理非严格单调性；returns含安全折扣与终止soft概率，与论文未折扣的理论H不同，不能据实现推导形式保证。可部署网络含预算学生，但不含动捕、估计和底层PD程序。docs明确失去障碍或机器人观测时z归零进入仅跟踪，并非安全停机；外部保护仍必需。

[知识页](../../wiki/entities/paper-supersafe-humanoid.md)
