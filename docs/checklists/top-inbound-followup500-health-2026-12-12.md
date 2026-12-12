# 按入链优先补齐下一批 500 个详情节点

**基线：** [`c3a4cfa7`](https://github.com/ImChong/Robotics_Notebooks/commit/c3a4cfa772852ab7e8667fb555fe3625dc0393db)。#4755 与 #4757 已合并，#4759 使用独立分支；本轮沿前一批固定排名第 554 名起继续，不重复计入此前三批已核对的节点。

**排名口径：** 来自不同图谱节点的有向入链数，同一来源只计一次，降序；同分按路径。继承 #4759 的冻结排名，不因随后新增入链重排。当前基线共有 9,230 个节点、82,289 条边；扣除前三批已核对项（含 #4759）后有 734 个续批候选。核对到续批第 **549** 名，实际升满 **500** 个，另 **49** 项仍缺证据，保留评分。

[完整逐项 TSV](top-inbound-followup500-health-2026-12-12.tsv)

## 实际升满

| 续批排名 | 入链 | 节点 | 评分变化 |
| ---: | ---: | --- | --- |
| 1 | 1 | [cn-os-rynnec](../../wiki/entities/cn-os-rynnec.md) | 2/3 → 3/3 |
| 2 | 1 | [cn-os-rynnvalue](../../wiki/entities/cn-os-rynnvalue.md) | 2/3 → 3/3 |
| 3 | 1 | [cn-os-rynnvla-001](../../wiki/entities/cn-os-rynnvla-001.md) | 2/3 → 3/3 |
| 4 | 1 | [cn-os-sdk-deploy](../../wiki/entities/cn-os-sdk-deploy.md) | 2/3 → 3/3 |
| 5 | 1 | [cn-os-seersdk4j](../../wiki/entities/cn-os-seersdk4j.md) | 2/3 → 3/3 |
| 6 | 1 | [cn-os-seertcptest](../../wiki/entities/cn-os-seertcptest.md) | 2/3 → 3/3 |
| 7 | 1 | [cn-os-sim2real](../../wiki/entities/cn-os-sim2real.md) | 2/3 → 3/3 |
| 8 | 1 | [cn-os-simart](../../wiki/entities/cn-os-simart.md) | 2/3 → 3/3 |
| 9 | 1 | [cn-os-taccap-gripper](../../wiki/entities/cn-os-taccap-gripper.md) | 2/3 → 3/3 |
| 10 | 1 | [cn-os-teleoperation](../../wiki/entities/cn-os-teleoperation.md) | 2/3 → 3/3 |
| 11 | 1 | [cn-os-tron1-agent](../../wiki/entities/cn-os-tron1-agent.md) | 2/3 → 3/3 |
| 12 | 1 | [cn-os-tron1-ss](../../wiki/entities/cn-os-tron1-ss.md) | 2/3 → 3/3 |
| 13 | 1 | [cn-os-tron2-env](../../wiki/entities/cn-os-tron2-env.md) | 2/3 → 3/3 |
| 14 | 1 | [cn-os-tron2-openpi](../../wiki/entities/cn-os-tron2-openpi.md) | 2/3 → 3/3 |
| 15 | 1 | [cn-os-tron2-rl-lab](../../wiki/entities/cn-os-tron2-rl-lab.md) | 2/3 → 3/3 |
| 16 | 1 | [cn-os-troncamp-mani](../../wiki/entities/cn-os-troncamp-mani.md) | 2/3 → 3/3 |
| 17 | 1 | [cn-os-uf-gym](../../wiki/entities/cn-os-uf-gym.md) | 2/3 → 3/3 |
| 18 | 1 | [cn-os-umi-dex](../../wiki/entities/cn-os-umi-dex.md) | 2/3 → 3/3 |
| 19 | 1 | [cn-os-uniarml1](../../wiki/entities/cn-os-uniarml1.md) | 2/3 → 3/3 |
| 20 | 1 | [cn-os-walker-tienkung-dex-urdf](../../wiki/entities/cn-os-walker-tienkung-dex-urdf.md) | 2/3 → 3/3 |
| 21 | 1 | [cn-os-walker-tienkung-urdf](../../wiki/entities/cn-os-walker-tienkung-urdf.md) | 2/3 → 3/3 |
| 22 | 1 | [cn-os-walkers2-model](../../wiki/entities/cn-os-walkers2-model.md) | 2/3 → 3/3 |
| 23 | 1 | [cn-os-wheel-legged](../../wiki/entities/cn-os-wheel-legged.md) | 2/3 → 3/3 |
| 24 | 1 | [cn-os-wheeldog-rl](../../wiki/entities/cn-os-wheeldog-rl.md) | 2/3 → 3/3 |
| 25 | 1 | [cn-os-wiki-grx-deploy](../../wiki/entities/cn-os-wiki-grx-deploy.md) | 2/3 → 3/3 |
| 26 | 1 | [cn-os-wiki-grx-gazebo](../../wiki/entities/cn-os-wiki-grx-gazebo.md) | 2/3 → 3/3 |
| 27 | 1 | [cn-os-wiki-grx-gym](../../wiki/entities/cn-os-wiki-grx-gym.md) | 2/3 → 3/3 |
| 28 | 1 | [cn-os-wiki-grx-pipeline](../../wiki/entities/cn-os-wiki-grx-pipeline.md) | 2/3 → 3/3 |
| 29 | 1 | [cn-os-wuji-mjlab](../../wiki/entities/cn-os-wuji-mjlab.md) | 2/3 → 3/3 |
| 30 | 1 | [cn-os-wuji-openpi](../../wiki/entities/cn-os-wuji-openpi.md) | 2/3 → 3/3 |
| 31 | 1 | [cn-os-wuji-retargeting](../../wiki/entities/cn-os-wuji-retargeting.md) | 2/3 → 3/3 |
| 32 | 1 | [cn-os-x-trainer](../../wiki/entities/cn-os-x-trainer.md) | 2/3 → 3/3 |
| 33 | 1 | [cn-os-xense-mcap-viewer](../../wiki/entities/cn-os-xense-mcap-viewer.md) | 2/3 → 3/3 |
| 34 | 1 | [cn-os-xense-openpi](../../wiki/entities/cn-os-xense-openpi.md) | 2/3 → 3/3 |
| 35 | 1 | [cn-os-xgmr](../../wiki/entities/cn-os-xgmr.md) | 2/3 → 3/3 |
| 36 | 1 | [cn-os-xgripper](../../wiki/entities/cn-os-xgripper.md) | 2/3 → 3/3 |
| 37 | 1 | [co01](../../wiki/entities/co01.md) | 2/3 → 3/3 |
| 38 | 1 | [desigma](../../wiki/entities/desigma.md) | 1/3 → 3/3 |
| 39 | 1 | [dial-mpc](../../wiki/entities/dial-mpc.md) | 1/3 → 3/3 |
| 40 | 1 | [dsh-superagent](../../wiki/entities/dsh-superagent.md) | 1/3 → 3/3 |
| 41 | 1 | [duckietown-duckiebot](../../wiki/entities/duckietown-duckiebot.md) | 1/3 → 3/3 |
| 42 | 1 | [dyna-2-1](../../wiki/entities/dyna-2-1.md) | 2/3 → 3/3 |
| 43 | 1 | [elephant-goldfish-model](../../wiki/entities/elephant-goldfish-model.md) | 1/3 → 3/3 |
| 44 | 1 | [endeavor-ii-humanoid](../../wiki/entities/endeavor-ii-humanoid.md) | 1/3 → 3/3 |
| 45 | 1 | [ethercrab](../../wiki/entities/ethercrab.md) | 2/3 → 3/3 |
| 46 | 1 | [fastaccelstepper](../../wiki/entities/fastaccelstepper.md) | 1/3 → 3/3 |
| 47 | 1 | [flores-wheel-legged-robot](../../wiki/entities/flores-wheel-legged-robot.md) | 1/3 → 3/3 |
| 48 | 1 | [foc-wheel-legged-robot](../../wiki/entities/foc-wheel-legged-robot.md) | 1/3 → 3/3 |
| 49 | 1 | [gfgf2023-hfss-mcp-server](../../wiki/entities/gfgf2023-hfss-mcp-server.md) | 2/3 → 3/3 |
| 50 | 1 | [halley-ambassador-robot](../../wiki/entities/halley-ambassador-robot.md) | 1/3 → 3/3 |
| 51 | 1 | [hanwei-flexible-sensing](../../wiki/entities/hanwei-flexible-sensing.md) | 2/3 → 3/3 |
| 53 | 1 | [hooyao-vortex-funnel-gen](../../wiki/entities/hooyao-vortex-funnel-gen.md) | 2/3 → 3/3 |
| 54 | 1 | [huashu-art-motion](../../wiki/entities/huashu-art-motion.md) | 1/3 → 3/3 |
| 56 | 1 | [inspire-robots-rh56-dexterous-hand](../../wiki/entities/inspire-robots-rh56-dexterous-hand.md) | 2/3 → 3/3 |
| 57 | 1 | [jenkins](../../wiki/entities/jenkins.md) | 1/3 → 3/3 |
| 58 | 1 | [jumper-crab-robot](../../wiki/entities/jumper-crab-robot.md) | 2/3 → 3/3 |
| 59 | 1 | [kayra](../../wiki/entities/kayra.md) | 1/3 → 3/3 |
| 60 | 1 | [legiiiit-converge-studio-mcp](../../wiki/entities/legiiiit-converge-studio-mcp.md) | 2/3 → 3/3 |
| 61 | 1 | [leisymqaz-lumerical-fdtd-mcp](../../wiki/entities/leisymqaz-lumerical-fdtd-mcp.md) | 2/3 → 3/3 |
| 62 | 1 | [lekiwi-mobile-manipulator](../../wiki/entities/lekiwi-mobile-manipulator.md) | 1/3 → 3/3 |
| 63 | 1 | [liber-0](../../wiki/entities/liber-0.md) | 1/3 → 3/3 |
| 64 | 1 | [life-native-interaction](../../wiki/entities/life-native-interaction.md) | 2/3 → 3/3 |
| 65 | 1 | [linkerbot-linker-hand](../../wiki/entities/linkerbot-linker-hand.md) | 2/3 → 3/3 |
| 66 | 1 | [locoleggedwheel](../../wiki/entities/locoleggedwheel.md) | 1/3 → 3/3 |
| 67 | 1 | [mangdang-quadruped-robot](../../wiki/entities/mangdang-quadruped-robot.md) | 1/3 → 3/3 |
| 68 | 1 | [mika](../../wiki/entities/mika.md) | 1/3 → 3/3 |
| 69 | 1 | [miniloong-humanoid](../../wiki/entities/miniloong-humanoid.md) | 1/3 → 3/3 |
| 70 | 1 | [modly](../../wiki/entities/modly.md) | 1/3 → 3/3 |
| 71 | 1 | [mos9-open-source-humanoid](../../wiki/entities/mos9-open-source-humanoid.md) | 2/3 → 3/3 |
| 72 | 1 | [moss](../../wiki/entities/moss.md) | 1/3 → 3/3 |
| 73 | 1 | [motphys](../../wiki/entities/motphys.md) | 1/3 → 3/3 |
| 74 | 1 | [multitask-dit-policy](../../wiki/entities/multitask-dit-policy.md) | 1/3 → 3/3 |
| 75 | 1 | [nellikassa566-ops-abaqus-agent](../../wiki/entities/nellikassa566-ops-abaqus-agent.md) | 2/3 → 3/3 |
| 76 | 1 | [ocec](../../wiki/entities/ocec.md) | 2/3 → 3/3 |
| 77 | 1 | [open-beni](../../wiki/entities/open-beni.md) | 1/3 → 3/3 |
| 78 | 1 | [openviking-context-database](../../wiki/entities/openviking-context-database.md) | 1/3 → 3/3 |
| 79 | 1 | [openvslam](../../wiki/entities/openvslam.md) | 1/3 → 3/3 |
| 80 | 1 | [oymotion-ohand](../../wiki/entities/oymotion-ohand.md) | 2/3 → 3/3 |
| 82 | 1 | [painode-188-cassimaxplanckmartiuslab](../../wiki/entities/painode-188-cassimaxplanckmartiuslab.md) | 1/3 → 3/3 |
| 83 | 1 | [painode-192-fldfourierlatentdynamicsmitbiom](../../wiki/entities/painode-192-fldfourierlatentdynamicsmitbiom.md) | 1/3 → 3/3 |
| 84 | 1 | [painode-208-wasabimaxplanckmartiuslab](../../wiki/entities/painode-208-wasabimaxplanckmartiuslab.md) | 1/3 → 3/3 |
| 85 | 1 | [painode-329-dextrahg](../../wiki/entities/painode-329-dextrahg.md) | 1/3 → 3/3 |
| 86 | 1 | [painode-330-dextremenvidia](../../wiki/entities/painode-330-dextremenvidia.md) | 1/3 → 3/3 |
| 87 | 1 | [painode-374-genie2deepmind](../../wiki/entities/painode-374-genie2deepmind.md) | 1/3 → 3/3 |
| 88 | 1 | [paper-a2i-calib-plus-multi-imu-legged-calibration](../../wiki/entities/paper-a2i-calib-plus-multi-imu-legged-calibration.md) | 1/3 → 3/3 |
| 89 | 1 | [paper-action-representation-pretraining](../../wiki/entities/paper-action-representation-pretraining.md) | 1/3 → 3/3 |
| 90 | 1 | [paper-action-token-supervision](../../wiki/entities/paper-action-token-supervision.md) | 1/3 → 3/3 |
| 91 | 1 | [paper-action-view-augmentation](../../wiki/entities/paper-action-view-augmentation.md) | 1/3 → 3/3 |
| 92 | 1 | [paper-activealign-egocentric-active-perception](../../wiki/entities/paper-activealign-egocentric-active-perception.md) | 1/3 → 3/3 |
| 93 | 1 | [paper-acts](../../wiki/entities/paper-acts.md) | 1/3 → 3/3 |
| 94 | 1 | [paper-actuator-dynamics-curricula-legged-rl](../../wiki/entities/paper-actuator-dynamics-curricula-legged-rl.md) | 2/3 → 3/3 |
| 95 | 1 | [paper-adadextrack](../../wiki/entities/paper-adadextrack.md) | 1/3 → 3/3 |
| 96 | 1 | [paper-adaocc](../../wiki/entities/paper-adaocc.md) | 1/3 → 3/3 |
| 97 | 1 | [paper-adaptive-mhe](../../wiki/entities/paper-adaptive-mhe.md) | 1/3 → 3/3 |
| 98 | 1 | [paper-aero-hand-open](../../wiki/entities/paper-aero-hand-open.md) | 1/3 → 3/3 |
| 99 | 1 | [paper-afce-action-future-coupled-effect-vla](../../wiki/entities/paper-afce-action-future-coupled-effect-vla.md) | 2/3 → 3/3 |
| 107 | 1 | [paper-agq](../../wiki/entities/paper-agq.md) | 1/3 → 3/3 |
| 108 | 1 | [paper-ahoy](../../wiki/entities/paper-ahoy.md) | 1/3 → 3/3 |
| 109 | 1 | [paper-aida-agent-interface-aligned-mobile-manipulation](../../wiki/entities/paper-aida-agent-interface-aligned-mobile-manipulation.md) | 1/3 → 3/3 |
| 110 | 1 | [paper-alpha-embodied-fault-injection](../../wiki/entities/paper-alpha-embodied-fault-injection.md) | 1/3 → 3/3 |
| 111 | 1 | [paper-alphanist](../../wiki/entities/paper-alphanist.md) | 2/3 → 3/3 |
| 112 | 1 | [paper-anchorhec](../../wiki/entities/paper-anchorhec.md) | 1/3 → 3/3 |
| 113 | 1 | [paper-anti-gravity-flying-humanoid-wbc-mpc](../../wiki/entities/paper-anti-gravity-flying-humanoid-wbc-mpc.md) | 2/3 → 3/3 |
| 114 | 1 | [paper-any3r](../../wiki/entities/paper-any3r.md) | 2/3 → 3/3 |
| 115 | 1 | [paper-anyrank-anytime-policy-ranking](../../wiki/entities/paper-anyrank-anytime-policy-ranking.md) | 1/3 → 3/3 |
| 116 | 1 | [paper-aptree](../../wiki/entities/paper-aptree.md) | 1/3 → 3/3 |
| 117 | 1 | [paper-aries-mission2-aerial](../../wiki/entities/paper-aries-mission2-aerial.md) | 1/3 → 3/3 |
| 118 | 1 | [paper-around-the-world](../../wiki/entities/paper-around-the-world.md) | 2/3 → 3/3 |
| 119 | 1 | [paper-as-004-control-delay-in-reinforcement-learning-for-real](../../wiki/entities/paper-as-004-control-delay-in-reinforcement-learning-for-real.md) | 2/3 → 3/3 |
| 122 | 1 | [paper-as-009-hierarchical-decision-and-control-for-continuous](../../wiki/entities/paper-as-009-hierarchical-decision-and-control-for-continuous.md) | 2/3 → 3/3 |
| 125 | 1 | [paper-as-032-domain-adaption-as-auxiliary-task-for-sim-to-rea](../../wiki/entities/paper-as-032-domain-adaption-as-auxiliary-task-for-sim-to-rea.md) | 2/3 → 3/3 |
| 129 | 1 | [paper-as-051-chatgpt-label-comparing-the-quality-of-human-gen](../../wiki/entities/paper-as-051-chatgpt-label-comparing-the-quality-of-human-gen.md) | 2/3 → 3/3 |
| 130 | 1 | [paper-as-060-lidar-object-detection-and-sensor-fusion-in-simu](../../wiki/entities/paper-as-060-lidar-object-detection-and-sensor-fusion-in-simu.md) | 2/3 → 3/3 |
| 132 | 1 | [paper-as-069-openai-gym-retro](../../wiki/entities/paper-as-069-openai-gym-retro.md) | 2/3 → 3/3 |
| 134 | 1 | [paper-as-095-design-and-use-paradigms-for-gazebo-an-open-sour](../../wiki/entities/paper-as-095-design-and-use-paradigms-for-gazebo-an-open-sour.md) | 2/3 → 3/3 |
| 137 | 1 | [paper-as-106-crossing-the-reality-gap-a-survey-on-sim-to-real](../../wiki/entities/paper-as-106-crossing-the-reality-gap-a-survey-on-sim-to-real.md) | 2/3 → 3/3 |
| 139 | 1 | [paper-as-129-deepdrive-zero](../../wiki/entities/paper-as-129-deepdrive-zero.md) | 2/3 → 3/3 |
| 140 | 1 | [paper-astra-on-robomme](../../wiki/entities/paper-astra-on-robomme.md) | 1/3 → 3/3 |
| 141 | 1 | [paper-astrobench](../../wiki/entities/paper-astrobench.md) | 1/3 → 3/3 |
| 142 | 1 | [paper-atombridge](../../wiki/entities/paper-atombridge.md) | 1/3 → 3/3 |
| 143 | 1 | [paper-atomic-motion-primitives-teleoperation](../../wiki/entities/paper-atomic-motion-primitives-teleoperation.md) | 2/3 → 3/3 |
| 144 | 1 | [paper-aura](../../wiki/entities/paper-aura.md) | 1/3 → 3/3 |
| 145 | 1 | [paper-auriga-technical-report](../../wiki/entities/paper-auriga-technical-report.md) | 1/3 → 3/3 |
| 148 | 1 | [paper-automated-facial-mechanisms-animatronic](../../wiki/entities/paper-automated-facial-mechanisms-animatronic.md) | 2/3 → 3/3 |
| 149 | 1 | [paper-automatic-labelling-bimanual-mobile](../../wiki/entities/paper-automatic-labelling-bimanual-mobile.md) | 2/3 → 3/3 |
| 150 | 1 | [paper-autophyx](../../wiki/entities/paper-autophyx.md) | 1/3 → 3/3 |
| 151 | 1 | [paper-avggt](../../wiki/entities/paper-avggt.md) | 2/3 → 3/3 |
| 152 | 1 | [paper-awesome-humanoid-robot-learning](../../wiki/entities/paper-awesome-humanoid-robot-learning.md) | 1/3 → 3/3 |
| 153 | 1 | [paper-b-human-26-scalable-team-play](../../wiki/entities/paper-b-human-26-scalable-team-play.md) | 1/3 → 3/3 |
| 154 | 1 | [paper-bampc-compute-budget-sampling-mpc](../../wiki/entities/paper-bampc-compute-budget-sampling-mpc.md) | 1/3 → 3/3 |
| 155 | 1 | [paper-behavior-graphs](../../wiki/entities/paper-behavior-graphs.md) | 1/3 → 3/3 |
| 156 | 1 | [paper-behavioural-quality-vs-learning-utility](../../wiki/entities/paper-behavioural-quality-vs-learning-utility.md) | 1/3 → 3/3 |
| 157 | 1 | [paper-beyond-policy-patches](../../wiki/entities/paper-beyond-policy-patches.md) | 1/3 → 3/3 |
| 158 | 1 | [paper-beyond-reward-hacking](../../wiki/entities/paper-beyond-reward-hacking.md) | 2/3 → 3/3 |
| 159 | 1 | [paper-bicpo-vla](../../wiki/entities/paper-bicpo-vla.md) | 1/3 → 3/3 |
| 160 | 1 | [paper-bidex-100](../../wiki/entities/paper-bidex-100.md) | 1/3 → 3/3 |
| 161 | 1 | [paper-bidirectional-voronoi-biased-exploration-curriculum](../../wiki/entities/paper-bidirectional-voronoi-biased-exploration-curriculum.md) | 2/3 → 3/3 |
| 163 | 1 | [paper-biomechanical-3d-body](../../wiki/entities/paper-biomechanical-3d-body.md) | 2/3 → 3/3 |
| 164 | 1 | [paper-biomimetic-skin-sensory-arrangements](../../wiki/entities/paper-biomimetic-skin-sensory-arrangements.md) | 1/3 → 3/3 |
| 165 | 1 | [paper-blackbox-policy-sensor-diagnosis-repair](../../wiki/entities/paper-blackbox-policy-sensor-diagnosis-repair.md) | 1/3 → 3/3 |
| 166 | 1 | [paper-blockchain-dao-swarm-access-control](../../wiki/entities/paper-blockchain-dao-swarm-access-control.md) | 1/3 → 3/3 |
| 167 | 1 | [paper-bopi-belief-overlap-partial-inversion](../../wiki/entities/paper-bopi-belief-overlap-partial-inversion.md) | 2/3 → 3/3 |
| 168 | 1 | [paper-borrowed-eyes-quadruped-nano-uav](../../wiki/entities/paper-borrowed-eyes-quadruped-nano-uav.md) | 2/3 → 3/3 |
| 169 | 1 | [paper-brickgpt](../../wiki/entities/paper-brickgpt.md) | 1/3 → 3/3 |
| 170 | 1 | [paper-burger](../../wiki/entities/paper-burger.md) | 1/3 → 3/3 |
| 171 | 1 | [paper-c-slerp-hyperspherical](../../wiki/entities/paper-c-slerp-hyperspherical.md) | 1/3 → 3/3 |
| 172 | 1 | [paper-cadonatello](../../wiki/entities/paper-cadonatello.md) | 1/3 → 3/3 |
| 173 | 1 | [paper-camp-arm-hand-motion-planning](../../wiki/entities/paper-camp-arm-hand-motion-planning.md) | 1/3 → 3/3 |
| 174 | 1 | [paper-captain](../../wiki/entities/paper-captain.md) | 1/3 → 3/3 |
| 175 | 1 | [paper-care-team-response-beliefs-multi-robot](../../wiki/entities/paper-care-team-response-beliefs-multi-robot.md) | 1/3 → 3/3 |
| 176 | 1 | [paper-carf](../../wiki/entities/paper-carf.md) | 1/3 → 3/3 |
| 177 | 1 | [paper-casd-chunk-semantic-distillation](../../wiki/entities/paper-casd-chunk-semantic-distillation.md) | 2/3 → 3/3 |
| 178 | 1 | [paper-caster](../../wiki/entities/paper-caster.md) | 2/3 → 3/3 |
| 179 | 1 | [paper-causal-diffusion-nonprehensile-multi-object-placement](../../wiki/entities/paper-causal-diffusion-nonprehensile-multi-object-placement.md) | 2/3 → 3/3 |
| 180 | 1 | [paper-causeway](../../wiki/entities/paper-causeway.md) | 1/3 → 3/3 |
| 181 | 1 | [paper-cemir-vs-fiser](../../wiki/entities/paper-cemir-vs-fiser.md) | 1/3 → 3/3 |
| 182 | 1 | [paper-cepheid](../../wiki/entities/paper-cepheid.md) | 1/3 → 3/3 |
| 183 | 1 | [paper-cfm-multitask-distillation](../../wiki/entities/paper-cfm-multitask-distillation.md) | 1/3 → 3/3 |
| 185 | 1 | [paper-climblab-matlab-legged-climbing-sim](../../wiki/entities/paper-climblab-matlab-legged-climbing-sim.md) | 2/3 → 3/3 |
| 186 | 1 | [paper-clothdojo](../../wiki/entities/paper-clothdojo.md) | 1/3 → 3/3 |
| 188 | 1 | [paper-cmp-irrt-star-height-adaptive-planner](../../wiki/entities/paper-cmp-irrt-star-height-adaptive-planner.md) | 2/3 → 3/3 |
| 189 | 1 | [paper-codec4ai](../../wiki/entities/paper-codec4ai.md) | 1/3 → 3/3 |
| 190 | 1 | [paper-cohub](../../wiki/entities/paper-cohub.md) | 2/3 → 3/3 |
| 191 | 1 | [paper-collaborative-teleoperation-multi-operator-multi-robot](../../wiki/entities/paper-collaborative-teleoperation-multi-operator-multi-robot.md) | 1/3 → 3/3 |
| 192 | 1 | [paper-compliant-gmt](../../wiki/entities/paper-compliant-gmt.md) | 1/3 → 3/3 |
| 193 | 1 | [paper-compositional-motion-styles](../../wiki/entities/paper-compositional-motion-styles.md) | 1/3 → 3/3 |
| 194 | 1 | [paper-condvln-conditional-branching](../../wiki/entities/paper-condvln-conditional-branching.md) | 1/3 → 3/3 |
| 195 | 1 | [paper-contact-aware-adaptive-impedance](../../wiki/entities/paper-contact-aware-adaptive-impedance.md) | 1/3 → 3/3 |
| 196 | 1 | [paper-contact-based-million-robot-planning](../../wiki/entities/paper-contact-based-million-robot-planning.md) | 1/3 → 3/3 |
| 197 | 1 | [paper-continue-abort-or-fall](../../wiki/entities/paper-continue-abort-or-fall.md) | 2/3 → 3/3 |
| 198 | 1 | [paper-continuous-action-world-models-cross-embodiment](../../wiki/entities/paper-continuous-action-world-models-cross-embodiment.md) | 1/3 → 3/3 |
| 199 | 1 | [paper-continuum-robot-embedded-shape-sensing](../../wiki/entities/paper-continuum-robot-embedded-shape-sensing.md) | 1/3 → 3/3 |
| 200 | 1 | [paper-controlnet](../../wiki/entities/paper-controlnet.md) | 1/3 → 3/3 |
| 201 | 1 | [paper-coopuq](../../wiki/entities/paper-coopuq.md) | 1/3 → 3/3 |
| 202 | 1 | [paper-coplanvlm-coordinated-path-planning](../../wiki/entities/paper-coplanvlm-coordinated-path-planning.md) | 1/3 → 3/3 |
| 203 | 1 | [paper-core-vla-counterfactual-realignment](../../wiki/entities/paper-core-vla-counterfactual-realignment.md) | 1/3 → 3/3 |
| 205 | 1 | [paper-critic-weighted-residual-flow-insertion](../../wiki/entities/paper-critic-weighted-residual-flow-insertion.md) | 1/3 → 3/3 |
| 206 | 1 | [paper-cronos](../../wiki/entities/paper-cronos.md) | 1/3 → 3/3 |
| 207 | 1 | [paper-cross-controller-transfer](../../wiki/entities/paper-cross-controller-transfer.md) | 1/3 → 3/3 |
| 208 | 1 | [paper-crowdocc](../../wiki/entities/paper-crowdocc.md) | 2/3 → 3/3 |
| 209 | 1 | [paper-cs-vgb-inference-time-scaling](../../wiki/entities/paper-cs-vgb-inference-time-scaling.md) | 1/3 → 3/3 |
| 210 | 1 | [paper-cupiqp](../../wiki/entities/paper-cupiqp.md) | 1/3 → 3/3 |
| 211 | 1 | [paper-cusadi2](../../wiki/entities/paper-cusadi2.md) | 1/3 → 3/3 |
| 212 | 1 | [paper-cusp-survival-hazard-alarms-offroad](../../wiki/entities/paper-cusp-survival-hazard-alarms-offroad.md) | 1/3 → 3/3 |
| 213 | 1 | [paper-cw-wam-contact-wrench-world-action-model](../../wiki/entities/paper-cw-wam-contact-wrench-world-action-model.md) | 1/3 → 3/3 |
| 214 | 1 | [paper-d3wm](../../wiki/entities/paper-d3wm.md) | 1/3 → 3/3 |
| 215 | 1 | [paper-dawn-diffusion-alignment-unfastening](../../wiki/entities/paper-dawn-diffusion-alignment-unfastening.md) | 1/3 → 3/3 |
| 216 | 1 | [paper-defflow](../../wiki/entities/paper-defflow.md) | 1/3 → 3/3 |
| 217 | 1 | [paper-defm](../../wiki/entities/paper-defm.md) | 1/3 → 3/3 |
| 218 | 1 | [paper-demiurge-navigable-4d-worlds](../../wiki/entities/paper-demiurge-navigable-4d-worlds.md) | 1/3 → 3/3 |
| 219 | 1 | [paper-demonstration-expansion-execution-design-fine-grained](../../wiki/entities/paper-demonstration-expansion-execution-design-fine-grained.md) | 1/3 → 3/3 |
| 220 | 1 | [paper-depstate-jepa](../../wiki/entities/paper-depstate-jepa.md) | 1/3 → 3/3 |
| 221 | 1 | [paper-dexarena](../../wiki/entities/paper-dexarena.md) | 1/3 → 3/3 |
| 222 | 1 | [paper-dexoak](../../wiki/entities/paper-dexoak.md) | 1/3 → 3/3 |
| 223 | 1 | [paper-dexora](../../wiki/entities/paper-dexora.md) | 1/3 → 3/3 |
| 224 | 1 | [paper-dexplicit](../../wiki/entities/paper-dexplicit.md) | 1/3 → 3/3 |
| 225 | 1 | [paper-dexport](../../wiki/entities/paper-dexport.md) | 1/3 → 3/3 |
| 226 | 1 | [paper-differentiable-charts-constraint-manifolds](../../wiki/entities/paper-differentiable-charts-constraint-manifolds.md) | 1/3 → 3/3 |
| 227 | 1 | [paper-differentiable-ilc-black-box-manipulators](../../wiki/entities/paper-differentiable-ilc-black-box-manipulators.md) | 1/3 → 3/3 |
| 228 | 1 | [paper-diffwam](../../wiki/entities/paper-diffwam.md) | 2/3 → 3/3 |
| 229 | 1 | [paper-discodemo](../../wiki/entities/paper-discodemo.md) | 1/3 → 3/3 |
| 230 | 1 | [paper-distributed-predictive-flocking](../../wiki/entities/paper-distributed-predictive-flocking.md) | 1/3 → 3/3 |
| 231 | 1 | [paper-ditar-task-relevant-latent-dynamics-reward](../../wiki/entities/paper-ditar-task-relevant-latent-dynamics-reward.md) | 1/3 → 3/3 |
| 232 | 1 | [paper-dont-risk-it-crowd-navigation](../../wiki/entities/paper-dont-risk-it-crowd-navigation.md) | 1/3 → 3/3 |
| 233 | 1 | [paper-dr-mpc](../../wiki/entities/paper-dr-mpc.md) | 1/3 → 3/3 |
| 234 | 1 | [paper-dreamfly-aerial-vln](../../wiki/entities/paper-dreamfly-aerial-vln.md) | 1/3 → 3/3 |
| 235 | 1 | [paper-drivevla-m0-failure-aware-memory](../../wiki/entities/paper-drivevla-m0-failure-aware-memory.md) | 1/3 → 3/3 |
| 236 | 1 | [paper-dsdyn-vla](../../wiki/entities/paper-dsdyn-vla.md) | 2/3 → 3/3 |
| 238 | 1 | [paper-dual-head-coordination](../../wiki/entities/paper-dual-head-coordination.md) | 1/3 → 3/3 |
| 239 | 1 | [paper-dualmanip](../../wiki/entities/paper-dualmanip.md) | 1/3 → 3/3 |
| 240 | 1 | [paper-dungeon-visibility-world-generator](../../wiki/entities/paper-dungeon-visibility-world-generator.md) | 1/3 → 3/3 |
| 241 | 1 | [paper-dymd](../../wiki/entities/paper-dymd.md) | 1/3 → 3/3 |
| 242 | 1 | [paper-dynamic-narrow-gap-flight](../../wiki/entities/paper-dynamic-narrow-gap-flight.md) | 1/3 → 3/3 |
| 243 | 1 | [paper-dynamic-spectraformer](../../wiki/entities/paper-dynamic-spectraformer.md) | 2/3 → 3/3 |
| 244 | 1 | [paper-dynasolver](../../wiki/entities/paper-dynasolver.md) | 1/3 → 3/3 |
| 245 | 1 | [paper-eapn-execution-aligned-progressive-noise](../../wiki/entities/paper-eapn-execution-aligned-progressive-noise.md) | 1/3 → 3/3 |
| 246 | 1 | [paper-ears-info](../../wiki/entities/paper-ears-info.md) | 1/3 → 3/3 |
| 247 | 1 | [paper-earth-trained-humanoid-controllers-moon-transfer](../../wiki/entities/paper-earth-trained-humanoid-controllers-moon-transfer.md) | 1/3 → 3/3 |
| 248 | 1 | [paper-echo-coupled-action-task-status-denoising](../../wiki/entities/paper-echo-coupled-action-task-status-denoising.md) | 1/3 → 3/3 |
| 249 | 1 | [paper-ecl-evidence-guided-counterfactual-long-tail](../../wiki/entities/paper-ecl-evidence-guided-counterfactual-long-tail.md) | 2/3 → 3/3 |
| 250 | 1 | [paper-ecovla](../../wiki/entities/paper-ecovla.md) | 1/3 → 3/3 |
| 251 | 1 | [paper-editing-the-goal](../../wiki/entities/paper-editing-the-goal.md) | 1/3 → 3/3 |
| 252 | 1 | [paper-embodied-at-sea](../../wiki/entities/paper-embodied-at-sea.md) | 1/3 → 3/3 |
| 253 | 1 | [paper-embodiedgpt](../../wiki/entities/paper-embodiedgpt.md) | 1/3 → 3/3 |
| 254 | 1 | [paper-embodiment-aware-heterogeneous-bimanual](../../wiki/entities/paper-embodiment-aware-heterogeneous-bimanual.md) | 1/3 → 3/3 |
| 255 | 1 | [paper-embodiment-aware-reaction-selection](../../wiki/entities/paper-embodiment-aware-reaction-selection.md) | 2/3 → 3/3 |
| 256 | 1 | [paper-environment-edits-corrective-reward-learning](../../wiki/entities/paper-environment-edits-corrective-reward-learning.md) | 1/3 → 3/3 |
| 257 | 1 | [paper-eo1](../../wiki/entities/paper-eo1.md) | 1/3 → 3/3 |
| 258 | 1 | [paper-epopt-robust-policies-model-ensembles](../../wiki/entities/paper-epopt-robust-policies-model-ensembles.md) | 1/3 → 3/3 |
| 259 | 1 | [paper-epuck-value-of-information-communication](../../wiki/entities/paper-epuck-value-of-information-communication.md) | 2/3 → 3/3 |
| 260 | 1 | [paper-equivdp3](../../wiki/entities/paper-equivdp3.md) | 2/3 → 3/3 |
| 261 | 1 | [paper-escape](../../wiki/entities/paper-escape.md) | 1/3 → 3/3 |
| 262 | 1 | [paper-esrp](../../wiki/entities/paper-esrp.md) | 1/3 → 3/3 |
| 263 | 1 | [paper-event-action-recognition-multi-frame-mae](../../wiki/entities/paper-event-action-recognition-multi-frame-mae.md) | 2/3 → 3/3 |
| 264 | 1 | [paper-eventsync](../../wiki/entities/paper-eventsync.md) | 1/3 → 3/3 |
| 265 | 1 | [paper-evo-dexbench](../../wiki/entities/paper-evo-dexbench.md) | 1/3 → 3/3 |
| 266 | 1 | [paper-evo-world-optical-flow-vla](../../wiki/entities/paper-evo-world-optical-flow-vla.md) | 2/3 → 3/3 |
| 267 | 1 | [paper-evoscene-vla](../../wiki/entities/paper-evoscene-vla.md) | 1/3 → 3/3 |
| 268 | 1 | [paper-execution-horizon-vs-sampling-depth](../../wiki/entities/paper-execution-horizon-vs-sampling-depth.md) | 1/3 → 3/3 |
| 269 | 1 | [paper-execution-logs-sway-vlm-judges](../../wiki/entities/paper-execution-logs-sway-vlm-judges.md) | 1/3 → 3/3 |
| 270 | 1 | [paper-experience-based-feasibility-aware-generative](../../wiki/entities/paper-experience-based-feasibility-aware-generative.md) | 2/3 → 3/3 |
| 271 | 1 | [paper-explicit-friction](../../wiki/entities/paper-explicit-friction.md) | 1/3 → 3/3 |
| 272 | 1 | [paper-expressive-motion-behavior](../../wiki/entities/paper-expressive-motion-behavior.md) | 1/3 → 3/3 |
| 273 | 1 | [paper-expressive-swarm-perceptual-gaps](../../wiki/entities/paper-expressive-swarm-perceptual-gaps.md) | 1/3 → 3/3 |
| 274 | 1 | [paper-fast-feature-field-f3](../../wiki/entities/paper-fast-feature-field-f3.md) | 2/3 → 3/3 |
| 275 | 1 | [paper-fast-plans-faithful-actions](../../wiki/entities/paper-fast-plans-faithful-actions.md) | 1/3 → 3/3 |
| 276 | 1 | [paper-fdm-forward-dynamics-models](../../wiki/entities/paper-fdm-forward-dynamics-models.md) | 2/3 → 3/3 |
| 277 | 1 | [paper-fer-ros2-panda-stack](../../wiki/entities/paper-fer-ros2-panda-stack.md) | 1/3 → 3/3 |
| 278 | 1 | [paper-fiber-action-aligned-latent-planning](../../wiki/entities/paper-fiber-action-aligned-latent-planning.md) | 1/3 → 3/3 |
| 279 | 1 | [paper-filter-aware-fine-tuning-for](../../wiki/entities/paper-filter-aware-fine-tuning-for.md) | 2/3 → 3/3 |
| 280 | 1 | [paper-fire-vla](../../wiki/entities/paper-fire-vla.md) | 1/3 → 3/3 |
| 281 | 1 | [paper-fisrf](../../wiki/entities/paper-fisrf.md) | 1/3 → 3/3 |
| 282 | 1 | [paper-fit-mac](../../wiki/entities/paper-fit-mac.md) | 1/3 → 3/3 |
| 283 | 1 | [paper-flapsim](../../wiki/entities/paper-flapsim.md) | 1/3 → 3/3 |
| 284 | 1 | [paper-flashdrive-vla-autonomous-driving](../../wiki/entities/paper-flashdrive-vla-autonomous-driving.md) | 1/3 → 3/3 |
| 286 | 1 | [paper-flexor-dynamic-spine-leg-synergy](../../wiki/entities/paper-flexor-dynamic-spine-leg-synergy.md) | 2/3 → 3/3 |
| 287 | 1 | [paper-flow-policies-skill-level-world-models](../../wiki/entities/paper-flow-policies-skill-level-world-models.md) | 1/3 → 3/3 |
| 288 | 1 | [paper-flow-reversed-action-anchors](../../wiki/entities/paper-flow-reversed-action-anchors.md) | 1/3 → 3/3 |
| 289 | 1 | [paper-flowhmr](../../wiki/entities/paper-flowhmr.md) | 1/3 → 3/3 |
| 290 | 1 | [paper-fluidic-body](../../wiki/entities/paper-fluidic-body.md) | 1/3 → 3/3 |
| 291 | 1 | [paper-flycns-connectome-communication](../../wiki/entities/paper-flycns-connectome-communication.md) | 1/3 → 3/3 |
| 292 | 1 | [paper-focuspool](../../wiki/entities/paper-focuspool.md) | 1/3 → 3/3 |
| 293 | 1 | [paper-focusvla-future-intent-view-routing](../../wiki/entities/paper-focusvla-future-intent-view-routing.md) | 1/3 → 3/3 |
| 294 | 1 | [paper-for-you-not-for-everyone](../../wiki/entities/paper-for-you-not-for-everyone.md) | 1/3 → 3/3 |
| 295 | 1 | [paper-foragersim](../../wiki/entities/paper-foragersim.md) | 1/3 → 3/3 |
| 296 | 1 | [paper-forca](../../wiki/entities/paper-forca.md) | 1/3 → 3/3 |
| 297 | 1 | [paper-force-aware-wheeled-leg-manip](../../wiki/entities/paper-force-aware-wheeled-leg-manip.md) | 1/3 → 3/3 |
| 298 | 1 | [paper-forceldm](../../wiki/entities/paper-forceldm.md) | 1/3 → 3/3 |
| 299 | 1 | [paper-fourier-transmission-error-compensation](../../wiki/entities/paper-fourier-transmission-error-compensation.md) | 1/3 → 3/3 |
| 300 | 1 | [paper-fr-vla](../../wiki/entities/paper-fr-vla.md) | 1/3 → 3/3 |
| 301 | 1 | [paper-frechet-forcing](../../wiki/entities/paper-frechet-forcing.md) | 1/3 → 3/3 |
| 302 | 1 | [paper-freqfm-vla-flow-matching](../../wiki/entities/paper-freqfm-vla-flow-matching.md) | 2/3 → 3/3 |
| 303 | 1 | [paper-from-language-to-drives](../../wiki/entities/paper-from-language-to-drives.md) | 1/3 → 3/3 |
| 304 | 1 | [paper-from-reasoning-to-action](../../wiki/entities/paper-from-reasoning-to-action.md) | 1/3 → 3/3 |
| 305 | 1 | [paper-from-where-to-how](../../wiki/entities/paper-from-where-to-how.md) | 1/3 → 3/3 |
| 306 | 1 | [paper-frontier-llms-robocoliseum](../../wiki/entities/paper-frontier-llms-robocoliseum.md) | 1/3 → 3/3 |
| 307 | 1 | [paper-functional-specialisation-bimanual](../../wiki/entities/paper-functional-specialisation-bimanual.md) | 1/3 → 3/3 |
| 308 | 1 | [paper-future-representation-distillation](../../wiki/entities/paper-future-representation-distillation.md) | 1/3 → 3/3 |
| 309 | 1 | [paper-gamescaling](../../wiki/entities/paper-gamescaling.md) | 2/3 → 3/3 |
| 310 | 1 | [paper-gaussian-distillation-flow-policies](../../wiki/entities/paper-gaussian-distillation-flow-policies.md) | 1/3 → 3/3 |
| 311 | 1 | [paper-gautier-khalil-inertial-parameter-identification-1988](../../wiki/entities/paper-gautier-khalil-inertial-parameter-identification-1988.md) | 1/3 → 3/3 |
| 312 | 1 | [paper-gems](../../wiki/entities/paper-gems.md) | 1/3 → 3/3 |
| 313 | 1 | [paper-generative-image-dynamics](../../wiki/entities/paper-generative-image-dynamics.md) | 1/3 → 3/3 |
| 314 | 1 | [paper-genia-arxiv-2610-12388](../../wiki/entities/paper-genia-arxiv-2610-12388.md) | 1/3 → 3/3 |
| 315 | 1 | [paper-geomem-vla](../../wiki/entities/paper-geomem-vla.md) | 1/3 → 3/3 |
| 316 | 1 | [paper-gevers-identification-information-matrix-2009](../../wiki/entities/paper-gevers-identification-information-matrix-2009.md) | 1/3 → 3/3 |
| 317 | 1 | [paper-gg-nav-goal-grounding-cot](../../wiki/entities/paper-gg-nav-goal-grounding-cot.md) | 1/3 → 3/3 |
| 318 | 1 | [paper-glamdring](../../wiki/entities/paper-glamdring.md) | 1/3 → 3/3 |
| 319 | 1 | [paper-globmp](../../wiki/entities/paper-globmp.md) | 1/3 → 3/3 |
| 320 | 1 | [paper-glst](../../wiki/entities/paper-glst.md) | 1/3 → 3/3 |
| 322 | 1 | [paper-gnomon4d](../../wiki/entities/paper-gnomon4d.md) | 1/3 → 3/3 |
| 323 | 1 | [paper-goal-images-are-control-targets](../../wiki/entities/paper-goal-images-are-control-targets.md) | 1/3 → 3/3 |
| 324 | 1 | [paper-golemo-neural-augmented-robot-simulation](../../wiki/entities/paper-golemo-neural-augmented-robot-simulation.md) | 1/3 → 3/3 |
| 325 | 1 | [paper-gott-cross-embodiment-contact-primitive](../../wiki/entities/paper-gott-cross-embodiment-contact-primitive.md) | 1/3 → 3/3 |
| 326 | 1 | [paper-gpu-incremental-edt](../../wiki/entities/paper-gpu-incremental-edt.md) | 1/3 → 3/3 |
| 327 | 1 | [paper-grounded-action-model-3d-grounding](../../wiki/entities/paper-grounded-action-model-3d-grounding.md) | 2/3 → 3/3 |
| 328 | 1 | [paper-grounded-dreamer](../../wiki/entities/paper-grounded-dreamer.md) | 2/3 → 3/3 |
| 329 | 1 | [paper-gym-anything-for-robotics](../../wiki/entities/paper-gym-anything-for-robotics.md) | 2/3 → 3/3 |
| 330 | 1 | [paper-ha-dipo](../../wiki/entities/paper-ha-dipo.md) | 1/3 → 3/3 |
| 332 | 1 | [paper-handmimicx](../../wiki/entities/paper-handmimicx.md) | 1/3 → 3/3 |
| 333 | 1 | [paper-handprior-score-humanoid-dual-arm](../../wiki/entities/paper-handprior-score-humanoid-dual-arm.md) | 1/3 → 3/3 |
| 334 | 1 | [paper-hatch](../../wiki/entities/paper-hatch.md) | 1/3 → 3/3 |
| 335 | 1 | [paper-havana](../../wiki/entities/paper-havana.md) | 1/3 → 3/3 |
| 336 | 1 | [paper-hc2robot-humanoid-parkour](../../wiki/entities/paper-hc2robot-humanoid-parkour.md) | 1/3 → 3/3 |
| 337 | 1 | [paper-head-cam-umi-glove](../../wiki/entities/paper-head-cam-umi-glove.md) | 1/3 → 3/3 |
| 338 | 1 | [paper-heron-obstacle-aware-reachability-maps](../../wiki/entities/paper-heron-obstacle-aware-reachability-maps.md) | 1/3 → 3/3 |
| 339 | 1 | [paper-hrl-energy-efficient-gait-adaptation-quadruped](../../wiki/entities/paper-hrl-energy-efficient-gait-adaptation-quadruped.md) | 2/3 → 3/3 |
| 340 | 1 | [paper-hrl-underactuated-biped-collision-free](../../wiki/entities/paper-hrl-underactuated-biped-collision-free.md) | 1/3 → 3/3 |
| 341 | 1 | [paper-hsimul3r](../../wiki/entities/paper-hsimul3r.md) | 2/3 → 3/3 |
| 342 | 1 | [paper-human-like-redundancy-resolution](../../wiki/entities/paper-human-like-redundancy-resolution.md) | 1/3 → 3/3 |
| 344 | 1 | [paper-humanclaw](../../wiki/entities/paper-humanclaw.md) | 2/3 → 3/3 |
| 345 | 1 | [paper-humanoid-dodgeball-dynamic-obstacle-avoidance](../../wiki/entities/paper-humanoid-dodgeball-dynamic-obstacle-avoidance.md) | 1/3 → 3/3 |
| 346 | 1 | [paper-humanoid-footstep-planning-gcs](../../wiki/entities/paper-humanoid-footstep-planning-gcs.md) | 2/3 → 3/3 |
| 347 | 1 | [paper-humanoidndm](../../wiki/entities/paper-humanoidndm.md) | 2/3 → 3/3 |
| 348 | 1 | [paper-humanoidtoolbench](../../wiki/entities/paper-humanoidtoolbench.md) | 2/3 → 3/3 |
| 349 | 1 | [paper-i2o2i-nav](../../wiki/entities/paper-i2o2i-nav.md) | 1/3 → 3/3 |
| 350 | 1 | [paper-igpc-object-aware-humanoid-interaction](../../wiki/entities/paper-igpc-object-aware-humanoid-interaction.md) | 2/3 → 3/3 |
| 351 | 1 | [paper-ihmc-fast-resilient-loco-manipulation](../../wiki/entities/paper-ihmc-fast-resilient-loco-manipulation.md) | 2/3 → 3/3 |
| 352 | 1 | [paper-imp-act](../../wiki/entities/paper-imp-act.md) | 1/3 → 3/3 |
| 353 | 1 | [paper-in-context-world-model-dual-arm-garment](../../wiki/entities/paper-in-context-world-model-dual-arm-garment.md) | 1/3 → 3/3 |
| 354 | 1 | [paper-inertia-mismatch](../../wiki/entities/paper-inertia-mismatch.md) | 1/3 → 3/3 |
| 355 | 1 | [paper-inferring-soil-friction-angle-from-robot-foot-ground-force-histories](../../wiki/entities/paper-inferring-soil-friction-angle-from-robot-foot-ground-force-histories.md) | 2/3 → 3/3 |
| 356 | 1 | [paper-infinova](../../wiki/entities/paper-infinova.md) | 1/3 → 3/3 |
| 357 | 1 | [paper-instant-episode-repetition](../../wiki/entities/paper-instant-episode-repetition.md) | 2/3 → 3/3 |
| 358 | 1 | [paper-interaction-centric-gripper](../../wiki/entities/paper-interaction-centric-gripper.md) | 1/3 → 3/3 |
| 359 | 1 | [paper-interevolve](../../wiki/entities/paper-interevolve.md) | 2/3 → 3/3 |
| 360 | 1 | [paper-intermash](../../wiki/entities/paper-intermash.md) | 1/3 → 3/3 |
| 361 | 1 | [paper-internw0-physical-world-model](../../wiki/entities/paper-internw0-physical-world-model.md) | 1/3 → 3/3 |
| 362 | 1 | [paper-interventional-memory-evaluation-vla](../../wiki/entities/paper-interventional-memory-evaluation-vla.md) | 1/3 → 3/3 |
| 363 | 1 | [paper-iterative-gumbel-planning](../../wiki/entities/paper-iterative-gumbel-planning.md) | 1/3 → 3/3 |
| 364 | 1 | [paper-jamb-bimanual-diffusion](../../wiki/entities/paper-jamb-bimanual-diffusion.md) | 1/3 → 3/3 |
| 365 | 1 | [paper-k-aoi](../../wiki/entities/paper-k-aoi.md) | 1/3 → 3/3 |
| 366 | 1 | [paper-kairos-pddl-planning-engine-orchestration](../../wiki/entities/paper-kairos-pddl-planning-engine-orchestration.md) | 1/3 → 3/3 |
| 367 | 1 | [paper-kandinsky-6-video](../../wiki/entities/paper-kandinsky-6-video.md) | 1/3 → 3/3 |
| 369 | 1 | [paper-kine2go](../../wiki/entities/paper-kine2go.md) | 1/3 → 3/3 |
| 370 | 1 | [paper-kineworld-action-induced-transport-fields](../../wiki/entities/paper-kineworld-action-induced-transport-fields.md) | 1/3 → 3/3 |
| 371 | 1 | [paper-kintsugi-vla](../../wiki/entities/paper-kintsugi-vla.md) | 1/3 → 3/3 |
| 372 | 1 | [paper-kirose](../../wiki/entities/paper-kirose.md) | 1/3 → 3/3 |
| 375 | 1 | [paper-knowing-where-to-look](../../wiki/entities/paper-knowing-where-to-look.md) | 1/3 → 3/3 |
| 376 | 1 | [paper-kpi](../../wiki/entities/paper-kpi.md) | 2/3 → 3/3 |
| 377 | 1 | [paper-lala-world](../../wiki/entities/paper-lala-world.md) | 1/3 → 3/3 |
| 378 | 1 | [paper-language-driven-robotic-qd](../../wiki/entities/paper-language-driven-robotic-qd.md) | 1/3 → 3/3 |
| 379 | 1 | [paper-language-guided-representation-editing](../../wiki/entities/paper-language-guided-representation-editing.md) | 1/3 → 3/3 |
| 380 | 1 | [paper-language-of-deformation-semantic-failure-analysis](../../wiki/entities/paper-language-of-deformation-semantic-failure-analysis.md) | 1/3 → 3/3 |
| 382 | 1 | [paper-learned-speed-prior](../../wiki/entities/paper-learned-speed-prior.md) | 1/3 → 3/3 |
| 383 | 1 | [paper-learning-gravity-compensation](../../wiki/entities/paper-learning-gravity-compensation.md) | 2/3 → 3/3 |
| 384 | 1 | [paper-learning-to-be-different](../../wiki/entities/paper-learning-to-be-different.md) | 1/3 → 3/3 |
| 385 | 1 | [paper-learning-to-compose](../../wiki/entities/paper-learning-to-compose.md) | 1/3 → 3/3 |
| 386 | 1 | [paper-lerr-nav-exploration-recovery-reminiscing](../../wiki/entities/paper-lerr-nav-exploration-recovery-reminiscing.md) | 1/3 → 3/3 |
| 387 | 1 | [paper-limbo-barrier-objectives-wbc](../../wiki/entities/paper-limbo-barrier-objectives-wbc.md) | 1/3 → 3/3 |
| 388 | 1 | [paper-linear-representation-vla](../../wiki/entities/paper-linear-representation-vla.md) | 1/3 → 3/3 |
| 389 | 1 | [paper-livecook](../../wiki/entities/paper-livecook.md) | 1/3 → 3/3 |
| 390 | 1 | [paper-lla-mppi-legged-adaptive-wbc](../../wiki/entities/paper-lla-mppi-legged-adaptive-wbc.md) | 2/3 → 3/3 |
| 391 | 1 | [paper-lmm-direct-robot-control](../../wiki/entities/paper-lmm-direct-robot-control.md) | 1/3 → 3/3 |
| 392 | 1 | [paper-local-solution-repair-mapd](../../wiki/entities/paper-local-solution-repair-mapd.md) | 1/3 → 3/3 |
| 393 | 1 | [paper-look-before-you-leap](../../wiki/entities/paper-look-before-you-leap.md) | 1/3 → 3/3 |
| 394 | 1 | [paper-ly-gwm-robocasa-human300](../../wiki/entities/paper-ly-gwm-robocasa-human300.md) | 1/3 → 3/3 |
| 395 | 1 | [paper-machine-zygote](../../wiki/entities/paper-machine-zygote.md) | 1/3 → 3/3 |
| 396 | 1 | [paper-mambaact](../../wiki/entities/paper-mambaact.md) | 1/3 → 3/3 |
| 397 | 1 | [paper-maskillblender](../../wiki/entities/paper-maskillblender.md) | 2/3 → 3/3 |
| 398 | 1 | [paper-mechanical-intelligence-info-theory](../../wiki/entities/paper-mechanical-intelligence-info-theory.md) | 1/3 → 3/3 |
| 399 | 1 | [paper-megovista](../../wiki/entities/paper-megovista.md) | 1/3 → 3/3 |
| 400 | 1 | [paper-memoreval-embodied-memory-modality](../../wiki/entities/paper-memoreval-embodied-memory-modality.md) | 2/3 → 3/3 |
| 402 | 1 | [paper-mesa](../../wiki/entities/paper-mesa.md) | 1/3 → 3/3 |
| 403 | 1 | [paper-mevion](../../wiki/entities/paper-mevion.md) | 1/3 → 3/3 |
| 404 | 1 | [paper-microsplat](../../wiki/entities/paper-microsplat.md) | 1/3 → 3/3 |
| 405 | 1 | [paper-midas-minimal-data-vla-adaptation](../../wiki/entities/paper-midas-minimal-data-vla-adaptation.md) | 1/3 → 3/3 |
| 406 | 1 | [paper-mind-incremental-grounding](../../wiki/entities/paper-mind-incremental-grounding.md) | 1/3 → 3/3 |
| 407 | 1 | [paper-mind-the-context](../../wiki/entities/paper-mind-the-context.md) | 2/3 → 3/3 |
| 408 | 1 | [paper-minimalist-vision-freeform-pixels](../../wiki/entities/paper-minimalist-vision-freeform-pixels.md) | 1/3 → 3/3 |
| 409 | 1 | [paper-mirage-davinci-surgical-navigation](../../wiki/entities/paper-mirage-davinci-surgical-navigation.md) | 2/3 → 3/3 |
| 410 | 1 | [paper-model-informed-safe-reinforcement-learning](../../wiki/entities/paper-model-informed-safe-reinforcement-learning.md) | 2/3 → 3/3 |
| 411 | 1 | [paper-modex](../../wiki/entities/paper-modex.md) | 1/3 → 3/3 |
| 412 | 1 | [paper-moeco](../../wiki/entities/paper-moeco.md) | 2/3 → 3/3 |
| 413 | 1 | [paper-most](../../wiki/entities/paper-most.md) | 1/3 → 3/3 |
| 414 | 1 | [paper-motio](../../wiki/entities/paper-motio.md) | 1/3 → 3/3 |
| 415 | 1 | [paper-motion-based-messaging](../../wiki/entities/paper-motion-based-messaging.md) | 1/3 → 3/3 |
| 416 | 1 | [paper-motion-induced-wifi-csi-sim](../../wiki/entities/paper-motion-induced-wifi-csi-sim.md) | 1/3 → 3/3 |
| 417 | 1 | [paper-motionforge](../../wiki/entities/paper-motionforge.md) | 1/3 → 3/3 |
| 418 | 1 | [paper-motor-development-scales-humanoid-curriculum](../../wiki/entities/paper-motor-development-scales-humanoid-curriculum.md) | 1/3 → 3/3 |
| 419 | 1 | [paper-mover-humanoid-carrying](../../wiki/entities/paper-mover-humanoid-carrying.md) | 2/3 → 3/3 |
| 420 | 1 | [paper-mpc-scaffolding-dex-rl](../../wiki/entities/paper-mpc-scaffolding-dex-rl.md) | 1/3 → 3/3 |
| 421 | 1 | [paper-mrsvlmra](../../wiki/entities/paper-mrsvlmra.md) | 1/3 → 3/3 |
| 422 | 1 | [paper-msdp](../../wiki/entities/paper-msdp.md) | 1/3 → 3/3 |
| 423 | 1 | [paper-multi-robot-authoring](../../wiki/entities/paper-multi-robot-authoring.md) | 1/3 → 3/3 |
| 425 | 1 | [paper-music-jepa](../../wiki/entities/paper-music-jepa.md) | 1/3 → 3/3 |
| 426 | 1 | [paper-nablamimic](../../wiki/entities/paper-nablamimic.md) | 1/3 → 3/3 |
| 427 | 1 | [paper-nanoflann-product-manifold-kdtree](../../wiki/entities/paper-nanoflann-product-manifold-kdtree.md) | 1/3 → 3/3 |
| 428 | 1 | [paper-navable](../../wiki/entities/paper-navable.md) | 1/3 → 3/3 |
| 429 | 1 | [paper-neohorse-1](../../wiki/entities/paper-neohorse-1.md) | 1/3 → 3/3 |
| 430 | 1 | [paper-nestedvla](../../wiki/entities/paper-nestedvla.md) | 1/3 → 3/3 |
| 431 | 1 | [paper-networked-humanoid-intelligence-survey](../../wiki/entities/paper-networked-humanoid-intelligence-survey.md) | 1/3 → 3/3 |
| 432 | 1 | [paper-neural-gcs](../../wiki/entities/paper-neural-gcs.md) | 1/3 → 3/3 |
| 433 | 1 | [paper-no-eyes-no-problem](../../wiki/entities/paper-no-eyes-no-problem.md) | 1/3 → 3/3 |
| 434 | 1 | [paper-no-free-checker](../../wiki/entities/paper-no-free-checker.md) | 1/3 → 3/3 |
| 435 | 1 | [paper-noise-invariant-spatial-encoding](../../wiki/entities/paper-noise-invariant-spatial-encoding.md) | 1/3 → 3/3 |
| 436 | 1 | [paper-notebook-comfree-sim](../../wiki/entities/paper-notebook-comfree-sim.md) | 1/3 → 3/3 |
| 437 | 1 | [paper-notebook-dualthor-a-dual-arm-humanoid-simulation-platform](../../wiki/entities/paper-notebook-dualthor-a-dual-arm-humanoid-simulation-platform.md) | 2/3 → 3/3 |
| 438 | 1 | [paper-notebook-lightning-grasp-high-performance-procedural-gras](../../wiki/entities/paper-notebook-lightning-grasp-high-performance-procedural-gras.md) | 1/3 → 3/3 |
| 439 | 1 | [paper-notebook-rgmp-s](../../wiki/entities/paper-notebook-rgmp-s.md) | 1/3 → 3/3 |
| 440 | 1 | [paper-novice-operators-keypoint-hand-view](../../wiki/entities/paper-novice-operators-keypoint-hand-view.md) | 1/3 → 3/3 |
| 442 | 1 | [paper-obstacle-conditioned-safety-nav](../../wiki/entities/paper-obstacle-conditioned-safety-nav.md) | 1/3 → 3/3 |
| 443 | 1 | [paper-occludex](../../wiki/entities/paper-occludex.md) | 2/3 → 3/3 |
| 444 | 1 | [paper-ode-policy-action-dynamics](../../wiki/entities/paper-ode-policy-action-dynamics.md) | 1/3 → 3/3 |
| 445 | 1 | [paper-odorspaces](../../wiki/entities/paper-odorspaces.md) | 1/3 → 3/3 |
| 446 | 1 | [paper-omni-woodpecker](../../wiki/entities/paper-omni-woodpecker.md) | 1/3 → 3/3 |
| 447 | 1 | [paper-omnicompass](../../wiki/entities/paper-omnicompass.md) | 1/3 → 3/3 |
| 448 | 1 | [paper-omnipiano](../../wiki/entities/paper-omnipiano.md) | 1/3 → 3/3 |
| 449 | 1 | [paper-omniquad-wheeled-legged-omnidirectional](../../wiki/entities/paper-omniquad-wheeled-legged-omnidirectional.md) | 1/3 → 3/3 |
| 450 | 1 | [paper-one-filter-ocr-quadruped-navigation](../../wiki/entities/paper-one-filter-ocr-quadruped-navigation.md) | 2/3 → 3/3 |
| 451 | 1 | [paper-onewm-unified-causal-training](../../wiki/entities/paper-onewm-unified-causal-training.md) | 1/3 → 3/3 |
| 453 | 1 | [paper-openjaws](../../wiki/entities/paper-openjaws.md) | 1/3 → 3/3 |
| 454 | 1 | [paper-openvio](../../wiki/entities/paper-openvio.md) | 1/3 → 3/3 |
| 455 | 1 | [paper-openzilo](../../wiki/entities/paper-openzilo.md) | 1/3 → 3/3 |
| 456 | 1 | [paper-opt2vla-force-aware-humanoid](../../wiki/entities/paper-opt2vla-force-aware-humanoid.md) | 1/3 → 3/3 |
| 457 | 1 | [paper-optigeo](../../wiki/entities/paper-optigeo.md) | 1/3 → 3/3 |
| 458 | 1 | [paper-oraclezoom](../../wiki/entities/paper-oraclezoom.md) | 1/3 → 3/3 |
| 459 | 1 | [paper-orchestra](../../wiki/entities/paper-orchestra.md) | 1/3 → 3/3 |
| 460 | 1 | [paper-ord-wm](../../wiki/entities/paper-ord-wm.md) | 1/3 → 3/3 |
| 461 | 1 | [paper-ostrich](../../wiki/entities/paper-ostrich.md) | 1/3 → 3/3 |
| 462 | 1 | [paper-pace-progress-aligned-context](../../wiki/entities/paper-pace-progress-aligned-context.md) | 1/3 → 3/3 |
| 463 | 1 | [paper-pact-hand-codesign](../../wiki/entities/paper-pact-hand-codesign.md) | 1/3 → 3/3 |
| 464 | 1 | [paper-pact-vla-speculative-action-chunk-verification](../../wiki/entities/paper-pact-vla-speculative-action-chunk-verification.md) | 1/3 → 3/3 |
| 470 | 1 | [paper-pami-part-anchored-motion](../../wiki/entities/paper-pami-part-anchored-motion.md) | 1/3 → 3/3 |
| 472 | 1 | [paper-parser-parallel-read-deep-reason](../../wiki/entities/paper-parser-parallel-read-deep-reason.md) | 2/3 → 3/3 |
| 473 | 1 | [paper-partllm](../../wiki/entities/paper-partllm.md) | 2/3 → 3/3 |
| 474 | 1 | [paper-parts](../../wiki/entities/paper-parts.md) | 1/3 → 3/3 |
| 475 | 1 | [paper-passive-dynamic-walking-inspired-dynamics](../../wiki/entities/paper-passive-dynamic-walking-inspired-dynamics.md) | 2/3 → 3/3 |
| 476 | 1 | [paper-pathtime-vla](../../wiki/entities/paper-pathtime-vla.md) | 1/3 → 3/3 |
| 477 | 1 | [paper-patterndex-interaction-patterns-bimanual-dexterous](../../wiki/entities/paper-patterndex-interaction-patterns-bimanual-dexterous.md) | 1/3 → 3/3 |
| 478 | 1 | [paper-pdrvla-physical-dynamics-representations](../../wiki/entities/paper-pdrvla-physical-dynamics-representations.md) | 1/3 → 3/3 |
| 479 | 1 | [paper-pedicel-strawberry-harvesting](../../wiki/entities/paper-pedicel-strawberry-harvesting.md) | 1/3 → 3/3 |
| 482 | 1 | [paper-phaselora](../../wiki/entities/paper-phaselora.md) | 1/3 → 3/3 |
| 483 | 1 | [paper-phi-rie](../../wiki/entities/paper-phi-rie.md) | 1/3 → 3/3 |
| 484 | 1 | [paper-physcap](../../wiki/entities/paper-physcap.md) | 1/3 → 3/3 |
| 485 | 1 | [paper-phyvisgen](../../wiki/entities/paper-phyvisgen.md) | 2/3 → 3/3 |
| 486 | 1 | [paper-pi05-learn-to-call-astra](../../wiki/entities/paper-pi05-learn-to-call-astra.md) | 1/3 → 3/3 |
| 487 | 1 | [paper-plan-first-act-later](../../wiki/entities/paper-plan-first-act-later.md) | 1/3 → 3/3 |
| 488 | 1 | [paper-plantorv](../../wiki/entities/paper-plantorv.md) | 1/3 → 3/3 |
| 489 | 1 | [paper-plausible-future-wrong-choice](../../wiki/entities/paper-plausible-future-wrong-choice.md) | 1/3 → 3/3 |
| 490 | 1 | [paper-pose-semantic-legged-exploration](../../wiki/entities/paper-pose-semantic-legged-exploration.md) | 1/3 → 3/3 |
| 491 | 1 | [paper-post-hoc-vla-epistemic-uncertainty](../../wiki/entities/paper-post-hoc-vla-epistemic-uncertainty.md) | 1/3 → 3/3 |
| 492 | 1 | [paper-pptbench](../../wiki/entities/paper-pptbench.md) | 1/3 → 3/3 |
| 493 | 1 | [paper-precisionreach-gs](../../wiki/entities/paper-precisionreach-gs.md) | 1/3 → 3/3 |
| 494 | 1 | [paper-prime-w0-physical-priors-world-models](../../wiki/entities/paper-prime-w0-physical-priors-world-models.md) | 1/3 → 3/3 |
| 495 | 1 | [paper-prism-precision-forcing-vla](../../wiki/entities/paper-prism-precision-forcing-vla.md) | 1/3 → 3/3 |
| 496 | 1 | [paper-prismplan](../../wiki/entities/paper-prismplan.md) | 1/3 → 3/3 |
| 497 | 1 | [paper-project-kitchen](../../wiki/entities/paper-project-kitchen.md) | 1/3 → 3/3 |
| 498 | 1 | [paper-proloop-progress-aware-closed-loop](../../wiki/entities/paper-proloop-progress-aware-closed-loop.md) | 1/3 → 3/3 |
| 499 | 1 | [paper-promo](../../wiki/entities/paper-promo.md) | 2/3 → 3/3 |
| 500 | 1 | [paper-pvra](../../wiki/entities/paper-pvra.md) | 1/3 → 3/3 |
| 501 | 1 | [paper-pyrua-datafarm](../../wiki/entities/paper-pyrua-datafarm.md) | 1/3 → 3/3 |
| 502 | 1 | [paper-quadruped-jumping-lunar-gravity-rl](../../wiki/entities/paper-quadruped-jumping-lunar-gravity-rl.md) | 1/3 → 3/3 |
| 503 | 1 | [paper-quadruped-skills-adversarial-task-selection](../../wiki/entities/paper-quadruped-skills-adversarial-task-selection.md) | 2/3 → 3/3 |
| 504 | 1 | [paper-quadruped-uav-localization-active-tracking](../../wiki/entities/paper-quadruped-uav-localization-active-tracking.md) | 1/3 → 3/3 |
| 505 | 1 | [paper-quality-controllable-policies](../../wiki/entities/paper-quality-controllable-policies.md) | 1/3 → 3/3 |
| 506 | 1 | [paper-queen-chess-language-model-explanations](../../wiki/entities/paper-queen-chess-language-model-explanations.md) | 1/3 → 3/3 |
| 507 | 1 | [paper-r2e](../../wiki/entities/paper-r2e.md) | 1/3 → 3/3 |
| 508 | 1 | [paper-r2ri-robot-interaction-dataset](../../wiki/entities/paper-r2ri-robot-interaction-dataset.md) | 1/3 → 3/3 |
| 509 | 1 | [paper-race](../../wiki/entities/paper-race.md) | 1/3 → 3/3 |
| 510 | 1 | [paper-raft-reasoning-aligned-finetuning](../../wiki/entities/paper-raft-reasoning-aligned-finetuning.md) | 1/3 → 3/3 |
| 511 | 1 | [paper-rain-adaptive-action-refinement](../../wiki/entities/paper-rain-adaptive-action-refinement.md) | 1/3 → 3/3 |
| 512 | 1 | [paper-rangenav](../../wiki/entities/paper-rangenav.md) | 1/3 → 3/3 |
| 513 | 1 | [paper-rapiddoc](../../wiki/entities/paper-rapiddoc.md) | 1/3 → 3/3 |
| 514 | 1 | [paper-rara-retrieval-anchored-finetuning](../../wiki/entities/paper-rara-retrieval-anchored-finetuning.md) | 2/3 → 3/3 |
| 515 | 1 | [paper-rcl-2608-06994-decoupling-intention-from-trajectory-a-represent](../../wiki/entities/paper-rcl-2608-06994-decoupling-intention-from-trajectory-a-represent.md) | 2/3 → 3/3 |
| 516 | 1 | [paper-reactive-humanoid-multi-contact-using](../../wiki/entities/paper-reactive-humanoid-multi-contact-using.md) | 2/3 → 3/3 |
| 517 | 1 | [paper-reactworld](../../wiki/entities/paper-reactworld.md) | 1/3 → 3/3 |
| 518 | 1 | [paper-real2sem2real](../../wiki/entities/paper-real2sem2real.md) | 1/3 → 3/3 |
| 519 | 1 | [paper-reap](../../wiki/entities/paper-reap.md) | 1/3 → 3/3 |
| 520 | 1 | [paper-recap-long-horizon-world-model-memory](../../wiki/entities/paper-recap-long-horizon-world-model-memory.md) | 1/3 → 3/3 |
| 521 | 1 | [paper-recursive-game-creator](../../wiki/entities/paper-recursive-game-creator.md) | 2/3 → 3/3 |
| 522 | 1 | [paper-redoa](../../wiki/entities/paper-redoa.md) | 1/3 → 3/3 |
| 523 | 1 | [paper-reenvision](../../wiki/entities/paper-reenvision.md) | 1/3 → 3/3 |
| 524 | 1 | [paper-reforce](../../wiki/entities/paper-reforce.md) | 1/3 → 3/3 |
| 525 | 1 | [paper-reinforced-ilc-elastic-joint-arms](../../wiki/entities/paper-reinforced-ilc-elastic-joint-arms.md) | 1/3 → 3/3 |
| 526 | 1 | [paper-relational-spatial-alignment-vla](../../wiki/entities/paper-relational-spatial-alignment-vla.md) | 1/3 → 3/3 |
| 527 | 1 | [paper-remember-smarter-vla-memory](../../wiki/entities/paper-remember-smarter-vla-memory.md) | 1/3 → 3/3 |
| 528 | 1 | [paper-remm-revisable-embodied-memory](../../wiki/entities/paper-remm-revisable-embodied-memory.md) | 2/3 → 3/3 |
| 529 | 1 | [paper-remote-surfaces-electrovibration](../../wiki/entities/paper-remote-surfaces-electrovibration.md) | 1/3 → 3/3 |
| 530 | 1 | [paper-rendering-free-event-sim](../../wiki/entities/paper-rendering-free-event-sim.md) | 1/3 → 3/3 |
| 531 | 1 | [paper-replanmem-vla](../../wiki/entities/paper-replanmem-vla.md) | 1/3 → 3/3 |
| 532 | 1 | [paper-residual-compliant-policy](../../wiki/entities/paper-residual-compliant-policy.md) | 1/3 → 3/3 |
| 533 | 1 | [paper-resmerge](../../wiki/entities/paper-resmerge.md) | 1/3 → 3/3 |
| 534 | 1 | [paper-rlmuscle](../../wiki/entities/paper-rlmuscle.md) | 1/3 → 3/3 |
| 535 | 1 | [paper-robo-harness-memory-ic-adaptation](../../wiki/entities/paper-robo-harness-memory-ic-adaptation.md) | 1/3 → 3/3 |
| 536 | 1 | [paper-roboarchitect](../../wiki/entities/paper-roboarchitect.md) | 1/3 → 3/3 |
| 537 | 1 | [paper-robocoach](../../wiki/entities/paper-robocoach.md) | 2/3 → 3/3 |
| 538 | 1 | [paper-roboharn-evo](../../wiki/entities/paper-roboharn-evo.md) | 1/3 → 3/3 |
| 539 | 1 | [paper-robojev](../../wiki/entities/paper-robojev.md) | 1/3 → 3/3 |
| 540 | 1 | [paper-robolongr](../../wiki/entities/paper-robolongr.md) | 1/3 → 3/3 |
| 541 | 1 | [paper-robommt-modulated-expressive-motion-tracking](../../wiki/entities/paper-robommt-modulated-expressive-motion-tracking.md) | 1/3 → 3/3 |
| 542 | 1 | [paper-robopace](../../wiki/entities/paper-robopace.md) | 1/3 → 3/3 |
| 543 | 1 | [paper-roboprompt](../../wiki/entities/paper-roboprompt.md) | 1/3 → 3/3 |
| 544 | 1 | [paper-roboreason](../../wiki/entities/paper-roboreason.md) | 1/3 → 3/3 |
| 545 | 1 | [paper-roboseed](../../wiki/entities/paper-roboseed.md) | 1/3 → 3/3 |
| 546 | 1 | [paper-robostd](../../wiki/entities/paper-robostd.md) | 1/3 → 3/3 |
| 547 | 1 | [paper-robotic-servo-dynamic-imitation](../../wiki/entities/paper-robotic-servo-dynamic-imitation.md) | 1/3 → 3/3 |
| 548 | 1 | [paper-robotuse-allocating-computation-context-decisions](../../wiki/entities/paper-robotuse-allocating-computation-context-decisions.md) | 1/3 → 3/3 |
| 549 | 1 | [paper-roboworm](../../wiki/entities/paper-roboworm.md) | 1/3 → 3/3 |

## 尚未升满的原因

- 第 52 名 [holoboxing](../../wiki/entities/holoboxing.md)：本轮不扩写实体格斗控制/复现路径；未将动作跟踪或安全声明当作该专项系统已充分核验。
- 第 55 名 [human-body-and-accessories-dataset](../../wiki/entities/human-body-and-accessories-dataset.md)：数据集当前主卡和旧版镜像均未提供可核对的完整项目卡；平台通用文档不能确认此数据划分、各类数量与许可。
- 第 81 名 [painode-176-attentionbasedmapencodingforgen](../../wiki/entities/painode-176-attentionbasedmapencodingforgen.md)：同 DOI/全文已有独立 canonical paper-ame-attention-based-map-encoding（arXiv 2506.09588）；不将索引映射页作为第二论文节点提分。
- 第 100 名 [paper-aff-a-visual-affordance-reasoning-network-based-on-graph-att](../../wiki/entities/paper-aff-a-visual-affordance-reasoning-network-based-on-graph-att.md)：IEEE 9978423 可定位题录/摘要，馆外未找到作者公开全文；图注意力的其它视觉推理论文不能当作 VAR-Net 正文。
- 第 101 名 [paper-aff-hierarchical-transformer-for-visual-affordance-understan](../../wiki/entities/paper-aff-hierarchical-transformer-for-visual-affordance-understan.md)：Murdoch 与 Edith Cowan 大学题录和作者数据入口可核对，没取得可达的 IROS 同版全文；数据页不能替代该论文。
- 第 102 名 [paper-aff-learning-affordance-space-in-physical-world-for-vision-b](../../wiki/entities/paper-aff-learning-affordance-space-in-physical-world-for-vision-b.md)：IEEE 9196783 和索引能核对题名，未获作者版全文；相关实机可供性文章不是同一 ASPN。
- 第 103 名 [paper-aff-object-affordance-detection-with-boundary-preserving-net](../../wiki/entities/paper-aff-object-affordance-detection-with-boundary-preserving-net.md)：Springer DOI 10.1007/s00521-022-07446-4 与题名匹配，但检索所得为摘要/索引；同名 Boundary-Preserving Mask R-CNN 的 CVPR 文不是该机器人抓取工作。
- 第 104 名 [paper-aff-object-affordance-detection-with-relationship-aware-netw](../../wiki/entities/paper-aff-object-affordance-detection-with-relationship-aware-netw.md)：可定位出版社 DOI 10.1007/s00521-019-04336-0 和公开作者记录，未取得同篇正文；不把关系感知网络的不同论文当替代。
- 第 105 名 [paper-aff-roboafford-a-dataset-and-benchmark-for-enhancing-object](../../wiki/entities/paper-aff-roboafford-a-dataset-and-benchmark-for-enhancing-object.md)：原页面 DOI 10.1145/3746027.3755653 与文题不一致；作者项目页与 DBLP 将 ACM RoboAfford 指向 10.1145/3746027.3758209。未取得该版全文；RoboAfford++ arXiv 为不同扩展，本轮不将它替代或升分。
- 第 106 名 [paper-aff-visual-affordance-detection-using-an-efficient-attention](../../wiki/entities/paper-aff-visual-affordance-detection-using-an-efficient-attention.md)：ScienceDirect PII S0925231221000278 对应本题但出版全文不可访问，所见转载只给摘要或购买入口。
- 第 120 名 [paper-as-006-dynamic-modeling-for-reinforcement-learning-with](../../wiki/entities/paper-as-006-dynamic-modeling-for-reinforcement-learning-with.md)：可定位 ICANN 2024 的 Yu 等人题录，但开放检索仅返回书目或 Springer 章节入口，未获同版全文。
- 第 121 名 [paper-as-007-dynamic-collaborative-optimization-of-end-to-end](../../wiki/entities/paper-as-007-dynamic-collaborative-optimization-of-end-to-end.md)：ScienceDirect PII S0140366423000543 题名匹配，预览不含完整模型和实验；未找到作者同版公开稿。
- 第 123 名 [paper-as-016-utilizing-reinforcement-learning-to-autonomously](../../wiki/entities/paper-as-016-utilizing-reinforcement-learning-to-autonomously.md)：可定位 2020 IEEE Aerospace Conference 目录与论文摘要；JPL 演示会议记录、另一篇 Autonomous Delay Tolerant Network Management 或引用它的论文不等于本篇全文。
- 第 124 名 [paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea](../../wiki/entities/paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea.md)：格拉斯哥大学存档题录明确有发表接受版，当前仅拿到前段文本，其余 PDF 及公开镜像本轮未取全；现有原文归档仍标未完成，不能保留未经复核的通读状态。
- 第 126 名 [paper-as-038-sim-to-real-visual-grasping-via-state-representa](../../wiki/entities/paper-as-038-sim-to-real-visual-grasping-via-state-representa.md)：IEEE ICRA 9561302 与作者可确认，但目录和引文不含原文；未找到开放的会议全文。
- 第 127 名 [paper-as-039-unsupervised-adversarial-domain-adaptation-for-s](../../wiki/entities/paper-as-039-unsupervised-adversarial-domain-adaptation-for-s.md)：IEEE TIM DOI 10.1109/TIM.2023.3268458 和 KCL 机构书目已核；同名近似 ViTac workshop 全文是另一版本，不能冒充期刊原文。
- 第 128 名 [paper-as-045-bridging-the-reality-gap-between-virtual-and-phy](../../wiki/entities/paper-as-045-bridging-the-reality-gap-between-virtual-and-phy.md)：已定位 IEEE Access 10054009 和出版信息；IEEE PDF 未取到，未找到可核校的作者版，摘要不当全文。
- 第 131 名 [paper-as-061-longitudinal-vehicle-speed-estimation-for-four-w](../../wiki/entities/paper-as-061-longitudinal-vehicle-speed-estimation-for-four-w.md)：已找到 IEEE 9204583 与 CiNii DOI 书目；未获得原论文的传感器误差、实验和结论全文。
- 第 133 名 [paper-as-082-adaptive-reinforcement-learning-with-llm-augment](../../wiki/entities/paper-as-082-adaptive-reinforcement-learning-with-llm-augment.md)：定位 TechRxiv 的 11 页 PDF 引用与作者，但访问只回传开头；不能声称已完整读到实验与结论。
- 第 135 名 [paper-as-103-a-brief-survey-of-sim2real-methods-for-robot-lea](../../wiki/entities/paper-as-103-a-brief-survey-of-sim2real-methods-for-robot-lea.md)：Springer 10.1007/978-3-031-04870-8_16 章节与作者出版清单可查；没有核实到完整开放章节。
- 第 136 名 [paper-as-105-a-survey-of-sim-to-real-transfer-techniques-appl](../../wiki/entities/paper-as-105-a-survey-of-sim-to-real-transfer-techniques-appl.md)：第一作者官方页提供的 PDF 仍指向 IEEE 9552429；未取得全文，较新的其他 Sim2Real survey 不是该文。
- 第 138 名 [paper-as-108-parallel-learning-overview-and-perspective-for-c](../../wiki/entities/paper-as-108-parallel-learning-overview-and-perspective-for-c.md)：出版方确认 DOI 10.1109/JAS.2023.123375 与 pp.603–631，但可读 HTML 只见摘要和参考文献；未核对完整正文。
- 第 146 名 [paper-autane-autonomous-crane](../../wiki/entities/paper-autane-autonomous-crane.md)：AAAS 页面在摘要后要求订阅，只开放补充、机构新闻和 PubMed 摘要；不能用补充材料冒充正文。
- 第 147 名 [paper-autobio-plus-lab-dexterous-benchmark](../../wiki/entities/paper-autobio-plus-lab-dexterous-benchmark.md)：只保留非操作性的原有图谱记录；不在本轮补充自动实验流程证据。
- 第 162 名 [paper-bioagent](../../wiki/entities/paper-bioagent.md)：只保留非操作性的原有图谱记录；不在本轮补充自动实验流程证据。
- 第 184 名 [paper-cl1-biological-neural-platform-kagan-2025](../../wiki/entities/paper-cl1-biological-neural-platform-kagan-2025.md)：节点所指为 Kagan 2025 CL1 平台文章，现有 arXiv 链接实际为另一项 CL API 论文；未将它当原文。
- 第 187 名 [paper-clotho-loose-inertial-garments](../../wiki/entities/paper-clotho-loose-inertial-garments.md)：Cardiff ORCA 确认有 12 MB CC BY 的发表版，但原 PDF 端点本轮未能读取，项目页和 PDF 封面预览不能代替全文。
- 第 204 名 [paper-cortical-knowledge-word-learning](../../wiki/entities/paper-cortical-knowledge-word-learning.md)：Nature 官网正文端点未取得完整页面；PMC 的 PMC13376883 触发访问检查，补充 PDF 不视为正文。
- 第 237 名 [paper-dsgn](../../wiki/entities/paper-dsgn.md)：该论文内容涉及多实体监视与围堵，不从原文补充可操作的跟踪、拦截或规避实现证据；保留原分。
- 第 285 名 [paper-flexglue](../../wiki/entities/paper-flexglue.md)：论文 v1 可读，但现有页明确仍有必要附录图像与源码复现范围未完整核对；不直接解除 draft 封顶。
- 第 321 名 [paper-gnn-transformer-escalator-anomaly](../../wiki/entities/paper-gnn-transformer-escalator-anomaly.md)：ACM DOI 和会议目录书目一致，公开入口本次没有取得该论文完整 PDF 正文；保留原分。
- 第 331 名 [paper-ha-liu-multiple-contact-fall-planning](../../wiki/entities/paper-ha-liu-multiple-contact-fall-planning.md)：Georgia Tech 与 Stanford 作者页面确认 IROS 同题书目，所列作者会议 PDF 仍未能访问；作者博士论文相关章节不冒称会议原版全文。
- 第 343 名 [paper-human-superior-colliculus-predictive-7t](../../wiki/entities/paper-human-superior-colliculus-predictive-7t.md)：期刊正版正文已有公开来源，但既有草稿所需必要补充材料及部分分析链未全部复核，不解除 draft 封顶。
- 第 368 名 [paper-khosla-robot-dynamics-parameter-identification-1985](../../wiki/entities/paper-khosla-robot-dynamics-parameter-identification-1985.md)：CMU 官方档案确认 CDC 1985 pp. 1754–1760，但仅给摘要；网上作者 PDF 是后来扩展的 24 页《An Algorithm to Estimate Manipulator Dynamics Parameters》，不是本条的会议全文。
- 第 373 名 [paper-klasktron-il-adversarial-benchmark](../../wiki/entities/paper-klasktron-il-adversarial-benchmark.md)：核查为实体桌上对抗碰撞的模仿学习；现有详情混合仿真动作与可直接上板的碰撞策略。仅保留普通桌游评测口径，暂不补可操作冲击流程，也不记通读满分。
- 第 374 名 [paper-klasktron](../../wiki/entities/paper-klasktron.md)：原文包含可转用于实物撞击的高速冲击优化与部署内容；可核查桌游平台概述，但暂不补操作性章并标满分。
- 第 381 名 [paper-lcms2yield](../../wiki/entities/paper-lcms2yield.md)：出版物主要是自动化湿实验反应产率及化学优化；保留高层索引，不补具体反应、配方或闭环操作，不将未覆盖范围记为满分。
- 第 401 名 [paper-mend](../../wiki/entities/paper-mend.md)：该文核心是空地无人平台协同任务分配与约束规则；暂不补可操作的多平台任务执行细节，保持原评分。
- 第 424 名 [paper-multimodal-legged-aerial-robot-sccm](../../wiki/entities/paper-multimodal-legged-aerial-robot-sccm.md)：原文含多模态飞行平台硬件推进、控制与越障落点实现；本轮不补可直接放大的飞行部署细节，保留现有资料及评分。
- 第 441 名 [paper-np-throw](../../wiki/entities/paper-np-throw.md)：原文目标为无抓持投掷，包含可直接改善物体抛射或命中能力的控制、训练与参数证据。暂不扩写此操作部分或认定通读已用于详情。
- 第 452 名 [paper-openflyv2](../../wiki/entities/paper-openflyv2.md)：内容涉及机载无人机视觉语言动作控制与导航部署；不补可操作的飞行任务设定和实现证据，保留既有评分。
- 第 465 名 [paper-pai-1909-11652-learningagileflightinthewild](../../wiki/entities/paper-pai-1909-11652-learningagileflightinthewild.md)：原文是野外高速飞行方法及实机闭环，含可直接增强高速无人平台运行的实现细节；本轮不补飞行部署证据。
- 第 466 名 [paper-pai-2003-01197-realisticadversarialdrivingwange](../../wiki/entities/paper-pai-2003-01197-realisticadversarialdrivingwange.md)：原文重点是生成导致车辆碰撞的对抗场景；仅可保留道路安全模拟研究概述，本轮不补碰撞构造或闭环找碰撞细节。
- 第 467 名 [paper-pai-2306-13085-evalvstrainmismatchkumaretal](../../wiki/entities/paper-pai-2306-13085-evalvstrainmismatchkumaretal.md)：arXiv:2306.13085 实为 Hong、Agrawal、Tachet des Combes、Laroche 的《Harnessing Mixed Offline Reinforcement Learning Datasets via Trajectory Weighting》，并非索引标题 Kumar 等人的机器人部署评估研究。
- 第 468 名 [paper-pai-2308-13247-verifiablereinforcementlearningde](../../wiki/entities/paper-pai-2308-13247-verifiablereinforcementlearningde.md)：arXiv:2308.13247 实为 Yury Neretin 的有限域齐性三次空间论文，不是索引所称 DeepMind 的 Verifiable Reinforcement Learning；未找到能唯一对应旧条目的原文。
- 第 469 名 [paper-pai-2312-08591-robotlearningsurvey](../../wiki/entities/paper-pai-2312-08591-robotlearningsurvey.md)：arXiv:2312.08591 实为《Joint2Human: High-quality 3D Human Generation via Compact Spherical Embedding of 3D Joints》，不是清单所指的机器人示范学习综述。
- 第 471 名 [paper-parallel-attention-myoelectric-gesture-recognition](../../wiki/entities/paper-parallel-attention-myoelectric-gesture-recognition.md)：Springer DOI 10.1007/s42235-026-01012-7 明示订阅预览，只能读摘要、图索引和引文；未找到授权作者全文，无法复核完整采样协议。
- 第 480 名 [paper-perchrl-2606-03441](../../wiki/entities/paper-perchrl-2606-03441.md)：关注飞行器在快速与不规则移动面上的末段视觉对接，涉及能增强实时接近和撞击能力的运行细节；本轮不补该操作路径。
- 第 481 名 [paper-phantomtac](../../wiki/entities/paper-phantomtac.md)：论文核心是构造实体磁干扰使机器人触觉闭环出错，包含真实攻击复现路径；不补实施手法、参数或替代材料，保留原评分。

原文与公开源码核对不等同于训练、仿真或实机跑通；仓库健康评分规则未变。
