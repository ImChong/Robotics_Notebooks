---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-475.md
sources:
  - ../../sources/repos/rank500-20261212-475.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/astranav-memory.md
summary: "阿里巴巴 开源项目 AstraNav-Memory（感知/导航）：视觉上下文压缩的终身具身导航（AstraNav 系列）…"
institutions:
  - alibaba
---

# AstraNav-Memory

## 一句话定义

**AstraNav-Memory** 是 [阿里巴巴](https://github.com/amap-cvlab) 公开的 **感知/导航** 开源项目：视觉上下文压缩的终身具身导航（AstraNav 系列）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第四层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 阿里巴巴 |
| 类别 | 感知/导航 |
| 官方组织 | https://github.com/amap-cvlab、https://github.com/alibaba-damo-academy |

## 原文边界核对

上游将图像中心记忆与压缩过程分述，模型表列 DS16-Context50。

只核对公开的记忆组件和快照；快照名称本身不代表任意序列长度可用。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `AstraNav-Memory` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人导航与路径执行](../methods/robot-navigation-workflow.md)：对照导航目标、规划与执行。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：对照相关方法与适用场景。

## 源码运行时序图

入口：`cd inference_code/hm3d-online && python goat-nav.py`（OVON 评测为同目录 `ovon-nav.py`；训练入口为 `train_code/run_train.sh` → `swift/cli/sft.py`）。以下为 `goat-nav.py` 的闭环推理主循环。

```mermaid
sequenceDiagram
    participant Main as goat-nav.py（主脚本）
    participant Sim as sim_utils.py / get_sim_agent（habitat_sim）
    participant Fr as frontier_utils.py（前沿检测）
    participant Bank as qwen_utils_goat.Bank（记忆库）
    participant GR as qwen_utils_goat.getresult
    participant VLM as Qwen2_5_VLForConditionalGeneration（含 DINOv3 压缩）
    participant Nav as habitat_sim.GreedyGeodesicFollower

    Main->>VLM: from_pretrained(checkpoint-20000) + AutoProcessor
    loop 每个 episode / 子任务
        Main->>Sim: get_sim_agent(sim_config, agent_config, scene_path, episode)
        Main->>Fr: get_topdown_map_from_sim，初始化 fog_of_war_mask
        loop total_steps < 2000
            Main->>Sim: sim.step('turn_left') x12（原地旋转一圈）
            Main->>Fr: reveal_fog_of_war + detect_frontier_waypoints
            Main->>Bank: add(spin 图像抽样, agent_state, 'spin')
            Main->>GR: getresult(bank, frontier_waypoints, 目标句子, use_compression=True, compression_times=2, dino_size='vitb16', image_length=50)
            GR->>Bank: get_spin_data()，transform_poses 转为局部坐标
            GR->>VLM: processor(text, images, use_compression...) 后 qwen.generate(max_new_tokens=512)
            VLM-->>GR: 文本输出
            GR->>GR: parse_response → 局部坐标与 is_final_decision
            GR-->>Main: target_position（最近前沿或终点），is_final_decision
            Main->>Nav: snap_point + find_path(target) 得到动作序列
            alt 路径规划异常
                Main->>Nav: 随机尝试其它前沿点
            end
            Main->>Sim: 逐个 sim.step(action)，收集 goto 图像
            Main->>Bank: add(goto 图像, 'goto')（下一轮循环开头）
        end
        Main->>Sim: MultiGoalShortestPath 计算 SR / SPL，写入 result_dict
    end
    Main->>Main: json.dump 结果并打印平均 SR/SPL
```

图依据：amap-cvlab/AstraNav-Memory@d32b59f，读过 README.md、inference_code/hm3d-online/goat-nav.py、qwen_utils_goat.py（getresult、Bank）、sim_utils.py、utils.py（get_sim_agent）、train_code/run_train.sh、train_code/transformers-4.57.1/.../modeling_qwen2_5_vl.py（压缩/DINO 相关片段）。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-475.md)

- [AstraNav-Memory 源码归档](../../sources/repos/astranav-memory.md)（<https://github.com/amap-cvlab/AstraNav-Memory>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：amap-cvlab/AstraNav-Memory@d32b59f，读过 README.md、inference_code/hm3d-online/{goat-nav.py,qwen_utils_goat.py,sim_utils.py,utils.py}、train_code/run_train.sh、train_code/transformers-4.57.1/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py（压缩相关片段）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [阿里巴巴 官方组织](https://github.com/amap-cvlab)
