# Unitree RobotSkills：宇树机器人技能库

- **类型：** repo
- **机构：** 宇树科技（Unitree Robotics）
- **官方仓库：** <https://github.com/unitreerobotics/unitree_robotskills>
- **固定提交：** [ee11abbb](https://github.com/unitreerobotics/unitree_robotskills/tree/ee11abbb6970f969efb1207e960459f137c91d41)
- **仓库许可：** [Apache-2.0](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/LICENSE)；随附第三方组件沿用各自许可。
- **核对范围：** 官方 README 全文（功能、演示、技能表、使用方式、目录、安全与许可），技能规范全文，R1-7a 分拣 README 与 SKILL 全文，静态追踪分拣入口、任务函数与机器人 I/O 接口。
- **通读：** 已完成

## 2026-12 更新

- [更新版 README](https://github.com/unitreerobotics/unitree_robotskills/blob/f0f3f2eaa9eca4c6fd1eb5389512f521babda6fe/README.md) · [导航规程](https://github.com/unitreerobotics/unitree_robotskills/blob/f0f3f2eaa9eca4c6fd1eb5389512f521babda6fe/skills/g1d-r1d-navigation/SKILL.md) · [项目页](https://hengguo-boop.github.io/unitree_robotskills.github.io/) · [宇树演示](https://www.youtube.com/watch?v=-fgTYV2K5ZQ)。
- 静态核对更新版 README、导航 README 和 SKILL，技能表共 13 行、10 类任务；合并后的卧室流程标为待真机端到端验证。视频经加速并删减等待，与评测数据分开。

## 一手资料与核对结果

- [官网仓库 README](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/README.md) 在此版本列出 10 个技能目录、8 类任务。R1-D 导航能与 G1-D 共用技能目录；下棋、画图等也有分机型实现。视频部分展示 R1-D 五子棋，但它不在此版本的技能目录表内。演示有加速并剪掉部分等待时间，不能据画面推断端到端耗时。
- [技能规范](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/docs/skill-conventions.md) 区分给智能体的 `SKILL.md`、给人的部署文档、工具代码、参考标定和不依赖硬件的测试。日志应留下图像、判断与执行结果。技能文档不是动作授权或低层控制器。
- [分拣说明](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/README.md) 与 [技能规程](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/SKILL.md) 对应同一个 4×6 马克笔盒案例。关节控制由用户接入，标定依赖具体机器人和场地。作者报告的模型用时和费用限于各自实验设置，不是统一评测或保证。
- [分拣入口](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/src/sorting/sort.py) 读取格位、检查状态、每次执行一个步骤。观察阶段由 [机器人接口](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/src/robot/rt.py) 的 `snap()` 获取带关节实测值的腕部图像，定位结果保存为 JSON；插放后须另行看图核验。相机 `frame()` 在[独立模块](https://github.com/unitreerobotics/unitree_robotskills/blob/ee11abbb6970f969efb1207e960459f137c91d41/skills/r17a-marker-sort/src/robot/grab.py)。命令退出不等于一条已下发的轨迹已取消。
- 本次未安装技能、调用模型或操作机器人；公开代码与作者的真机演示均不等于独立复现。

[站内详情](../../wiki/entities/unitree-robotskills.md)
