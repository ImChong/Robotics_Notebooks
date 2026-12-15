# 按入链优先补齐下一批 500 个详情节点

**基线：** [`2ec0d822`](https://github.com/ImChong/Robotics_Notebooks/commit/2ec0d82235dbfc0b59fbaf1579d696d8e74cc054)。#4755 与 #4757 已核对的详情和已记录缺口不在本轮重复计数；本轮从上批续批第 214 名往后。

**排名口径：** 来自不同图谱节点的有向入链数，同一来源只计一次，降序；同分按路径。固定基线共有 9,230 个节点、82,266 条边，排除前两批已处理项后有 1,287 个候选未满分节点。核对到续批第 **553** 名，实际升满 **500** 个，另 **53** 项仍缺证据，保留评分。

[完整逐项 TSV](top-inbound-next500-health-2026-12-12.tsv)

## 实际升满

| 续批排名 | 入链 | 节点 | 评分变化 |
| ---: | ---: | --- | --- |
| 1 | 3 | [paper-fineart-vla](../../wiki/entities/paper-fineart-vla.md) | 1/3 → 3/3 |
| 2 | 3 | [paper-foldnet-plus-plus](../../wiki/entities/paper-foldnet-plus-plus.md) | 1/3 → 3/3 |
| 3 | 3 | [paper-fpsa-r2s2r](../../wiki/entities/paper-fpsa-r2s2r.md) | 1/3 → 3/3 |
| 4 | 3 | [paper-frognano-4b-coding-agent](../../wiki/entities/paper-frognano-4b-coding-agent.md) | 2/3 → 3/3 |
| 5 | 3 | [paper-goag](../../wiki/entities/paper-goag.md) | 1/3 → 3/3 |
| 6 | 3 | [paper-gpt-6-astra-embodied-intelligence](../../wiki/entities/paper-gpt-6-astra-embodied-intelligence.md) | 2/3 → 3/3 |
| 7 | 3 | [paper-grid-general-robot-intelligence-development](../../wiki/entities/paper-grid-general-robot-intelligence-development.md) | 2/3 → 3/3 |
| 8 | 3 | [paper-gvla-gripper-aware-vla](../../wiki/entities/paper-gvla-gripper-aware-vla.md) | 1/3 → 3/3 |
| 9 | 3 | [paper-hermite-curves-vla-trajectory-priors](../../wiki/entities/paper-hermite-curves-vla-trajectory-priors.md) | 1/3 → 3/3 |
| 10 | 3 | [paper-hktex-heat-kernel-textures](../../wiki/entities/paper-hktex-heat-kernel-textures.md) | 1/3 → 3/3 |
| 11 | 3 | [paper-humanoid-fly-inspired-rnn](../../wiki/entities/paper-humanoid-fly-inspired-rnn.md) | 1/3 → 3/3 |
| 12 | 3 | [paper-humanoidttt](../../wiki/entities/paper-humanoidttt.md) | 1/3 → 3/3 |
| 13 | 3 | [paper-ici-vla-spatiotemporal-icl](../../wiki/entities/paper-ici-vla-spatiotemporal-icl.md) | 2/3 → 3/3 |
| 14 | 3 | [paper-imle-vla](../../wiki/entities/paper-imle-vla.md) | 1/3 → 3/3 |
| 15 | 3 | [paper-infonce-geometry](../../wiki/entities/paper-infonce-geometry.md) | 1/3 → 3/3 |
| 16 | 3 | [paper-keygen](../../wiki/entities/paper-keygen.md) | 1/3 → 3/3 |
| 17 | 3 | [paper-learning-to-jump-from-pixels](../../wiki/entities/paper-learning-to-jump-from-pixels.md) | 2/3 → 3/3 |
| 18 | 3 | [paper-libero-perm-personalized-manipulation](../../wiki/entities/paper-libero-perm-personalized-manipulation.md) | 1/3 → 3/3 |
| 19 | 3 | [paper-locateanything](../../wiki/entities/paper-locateanything.md) | 2/3 → 3/3 |
| 20 | 3 | [paper-loopermuscle](../../wiki/entities/paper-loopermuscle.md) | 2/3 → 3/3 |
| 21 | 3 | [paper-mallinson-one-sided-fluxes](../../wiki/entities/paper-mallinson-one-sided-fluxes.md) | 1/3 → 3/3 |
| 22 | 3 | [paper-maniunit](../../wiki/entities/paper-maniunit.md) | 1/3 → 3/3 |
| 23 | 3 | [paper-mapo-motion-tracking](../../wiki/entities/paper-mapo-motion-tracking.md) | 2/3 → 3/3 |
| 24 | 3 | [paper-mimicagent](../../wiki/entities/paper-mimicagent.md) | 2/3 → 3/3 |
| 25 | 3 | [paper-mimicx](../../wiki/entities/paper-mimicx.md) | 1/3 → 3/3 |
| 26 | 3 | [paper-mini-cheetah-platform](../../wiki/entities/paper-mini-cheetah-platform.md) | 2/3 → 3/3 |
| 27 | 3 | [paper-minimalist-compliance-control](../../wiki/entities/paper-minimalist-compliance-control.md) | 1/3 → 3/3 |
| 28 | 3 | [paper-momad](../../wiki/entities/paper-momad.md) | 2/3 → 3/3 |
| 29 | 3 | [paper-morphometric-imitation](../../wiki/entities/paper-morphometric-imitation.md) | 1/3 → 3/3 |
| 30 | 3 | [paper-multi-view-latent-action-pretraining-cross-embodiment](../../wiki/entities/paper-multi-view-latent-action-pretraining-cross-embodiment.md) | 1/3 → 3/3 |
| 31 | 3 | [paper-multimodal-legged-arrl](../../wiki/entities/paper-multimodal-legged-arrl.md) | 1/3 → 3/3 |
| 32 | 3 | [paper-notebook-architecture-is-all-you-need-diversity-enabled-s](../../wiki/entities/paper-notebook-architecture-is-all-you-need-diversity-enabled-s.md) | 2/3 → 3/3 |
| 33 | 3 | [paper-notebook-dexterity-from-smart-lenses-multi-fingered-robot](../../wiki/entities/paper-notebook-dexterity-from-smart-lenses-multi-fingered-robot.md) | 1/3 → 3/3 |
| 34 | 3 | [paper-notebook-dijit-a-robotic-head-for-an-active-observer](../../wiki/entities/paper-notebook-dijit-a-robotic-head-for-an-active-observer.md) | 2/3 → 3/3 |
| 35 | 3 | [paper-notebook-okami-teaching-humanoid-robots-manipulation-skil](../../wiki/entities/paper-notebook-okami-teaching-humanoid-robots-manipulation-skil.md) | 1/3 → 3/3 |
| 36 | 3 | [paper-notebook-pyroki](../../wiki/entities/paper-notebook-pyroki.md) | 1/3 → 3/3 |
| 37 | 3 | [paper-nphm](../../wiki/entities/paper-nphm.md) | 2/3 → 3/3 |
| 38 | 3 | [paper-omnicalib](../../wiki/entities/paper-omnicalib.md) | 1/3 → 3/3 |
| 39 | 3 | [paper-omnihoi](../../wiki/entities/paper-omnihoi.md) | 1/3 → 3/3 |
| 40 | 3 | [paper-omnimimic](../../wiki/entities/paper-omnimimic.md) | 1/3 → 3/3 |
| 41 | 3 | [paper-onevomemory](../../wiki/entities/paper-onevomemory.md) | 1/3 → 3/3 |
| 42 | 3 | [paper-oss-detect-restore-resume](../../wiki/entities/paper-oss-detect-restore-resume.md) | 1/3 → 3/3 |
| 43 | 3 | [paper-pacer](../../wiki/entities/paper-pacer.md) | 1/3 → 3/3 |
| 44 | 3 | [paper-pixverse-r2](../../wiki/entities/paper-pixverse-r2.md) | 1/3 → 3/3 |
| 45 | 3 | [paper-points-as-tori](../../wiki/entities/paper-points-as-tori.md) | 1/3 → 3/3 |
| 46 | 3 | [paper-proxidex](../../wiki/entities/paper-proxidex.md) | 1/3 → 3/3 |
| 47 | 3 | [paper-qlaun](../../wiki/entities/paper-qlaun.md) | 2/3 → 3/3 |
| 48 | 3 | [paper-raft-thruster-fault](../../wiki/entities/paper-raft-thruster-fault.md) | 2/3 → 3/3 |
| 49 | 3 | [paper-reacthuman](../../wiki/entities/paper-reacthuman.md) | 1/3 → 3/3 |
| 50 | 3 | [paper-recoverfly-aerial-vln](../../wiki/entities/paper-recoverfly-aerial-vln.md) | 1/3 → 3/3 |
| 51 | 3 | [paper-residual-policy-shared-autonomy](../../wiki/entities/paper-residual-policy-shared-autonomy.md) | 1/3 → 3/3 |
| 52 | 3 | [paper-rfc-residual-force-control](../../wiki/entities/paper-rfc-residual-force-control.md) | 1/3 → 3/3 |
| 53 | 3 | [paper-robofqe](../../wiki/entities/paper-robofqe.md) | 1/3 → 3/3 |
| 54 | 3 | [paper-robotwin-phys](../../wiki/entities/paper-robotwin-phys.md) | 1/3 → 3/3 |
| 56 | 3 | [paper-rofacto](../../wiki/entities/paper-rofacto.md) | 2/3 → 3/3 |
| 57 | 3 | [paper-sample-simulate-select](../../wiki/entities/paper-sample-simulate-select.md) | 1/3 → 3/3 |
| 58 | 3 | [paper-sando](../../wiki/entities/paper-sando.md) | 1/3 → 3/3 |
| 59 | 3 | [paper-self-adaptive-vla](../../wiki/entities/paper-self-adaptive-vla.md) | 1/3 → 3/3 |
| 60 | 3 | [paper-self-supervised-control](../../wiki/entities/paper-self-supervised-control.md) | 2/3 → 3/3 |
| 61 | 3 | [paper-semigroup-jepa](../../wiki/entities/paper-semigroup-jepa.md) | 1/3 → 3/3 |
| 62 | 3 | [paper-soma-surface-observations-muscle-anatomy](../../wiki/entities/paper-soma-surface-observations-muscle-anatomy.md) | 2/3 → 3/3 |
| 63 | 3 | [paper-space-mining-with-robotics](../../wiki/entities/paper-space-mining-with-robotics.md) | 1/3 → 3/3 |
| 64 | 3 | [paper-srdf-vln-flywheel](../../wiki/entities/paper-srdf-vln-flywheel.md) | 1/3 → 3/3 |
| 65 | 3 | [paper-state-readout-decoupling](../../wiki/entities/paper-state-readout-decoupling.md) | 1/3 → 3/3 |
| 66 | 3 | [paper-steeract-few-shot-temporal-steering](../../wiki/entities/paper-steeract-few-shot-temporal-steering.md) | 2/3 → 3/3 |
| 67 | 3 | [paper-streamingwam](../../wiki/entities/paper-streamingwam.md) | 1/3 → 3/3 |
| 68 | 3 | [paper-swingbot](../../wiki/entities/paper-swingbot.md) | 1/3 → 3/3 |
| 69 | 3 | [paper-tadreamer](../../wiki/entities/paper-tadreamer.md) | 1/3 → 3/3 |
| 70 | 3 | [paper-tfgca-chunked-vla](../../wiki/entities/paper-tfgca-chunked-vla.md) | 2/3 → 3/3 |
| 71 | 3 | [paper-thinking-in-video](../../wiki/entities/paper-thinking-in-video.md) | 2/3 → 3/3 |
| 72 | 3 | [paper-thinkworld](../../wiki/entities/paper-thinkworld.md) | 1/3 → 3/3 |
| 73 | 3 | [paper-toss-framework](../../wiki/entities/paper-toss-framework.md) | 1/3 → 3/3 |
| 74 | 3 | [paper-umi-live](../../wiki/entities/paper-umi-live.md) | 1/3 → 3/3 |
| 75 | 3 | [paper-unimate](../../wiki/entities/paper-unimate.md) | 1/3 → 3/3 |
| 76 | 3 | [paper-unimpa](../../wiki/entities/paper-unimpa.md) | 1/3 → 3/3 |
| 77 | 3 | [paper-vane](../../wiki/entities/paper-vane.md) | 1/3 → 3/3 |
| 78 | 3 | [paper-vidu-s2](../../wiki/entities/paper-vidu-s2.md) | 1/3 → 3/3 |
| 79 | 3 | [paper-vision-aided-dynamic-exploration-mini-cheetah](../../wiki/entities/paper-vision-aided-dynamic-exploration-mini-cheetah.md) | 2/3 → 3/3 |
| 80 | 3 | [paper-x2streaming-tts](../../wiki/entities/paper-x2streaming-tts.md) | 2/3 → 3/3 |
| 81 | 3 | [paper-xiaomi-cocktailasr-1](../../wiki/entities/paper-xiaomi-cocktailasr-1.md) | 2/3 → 3/3 |
| 82 | 3 | [paper-xr2-bimanual-household](../../wiki/entities/paper-xr2-bimanual-household.md) | 1/3 → 3/3 |
| 83 | 3 | [particles4all](../../wiki/entities/particles4all.md) | 2/3 → 3/3 |
| 84 | 3 | [pollen-reachy2](../../wiki/entities/pollen-reachy2.md) | 2/3 → 3/3 |
| 85 | 3 | [s2mon123-fep-agent-hub](../../wiki/entities/s2mon123-fep-agent-hub.md) | 2/3 → 3/3 |
| 86 | 3 | [sensenova-u1-5](../../wiki/entities/sensenova-u1-5.md) | 2/3 → 3/3 |
| 87 | 3 | [sharpa-d01-robot](../../wiki/entities/sharpa-d01-robot.md) | 2/3 → 3/3 |
| 88 | 3 | [unilidar-sdk2](../../wiki/entities/unilidar-sdk2.md) | 2/3 → 3/3 |
| 89 | 3 | [unitree-legged-sdk](../../wiki/entities/unitree-legged-sdk.md) | 2/3 → 3/3 |
| 90 | 3 | [unlimited-ocr-2](../../wiki/entities/unlimited-ocr-2.md) | 1/3 → 3/3 |
| 91 | 3 | [v0v1kkk-freecad-engineering](../../wiki/entities/v0v1kkk-freecad-engineering.md) | 2/3 → 3/3 |
| 92 | 3 | [vercel-agent-browser-skill](../../wiki/entities/vercel-agent-browser-skill.md) | 1/3 → 3/3 |
| 93 | 3 | [voicestudio](../../wiki/entities/voicestudio.md) | 2/3 → 3/3 |
| 94 | 3 | [wjc9011-comsol-multiphysics-mcp](../../wiki/entities/wjc9011-comsol-multiphysics-mcp.md) | 2/3 → 3/3 |
| 95 | 3 | [z1-sdk](../../wiki/entities/z1-sdk.md) | 2/3 → 3/3 |
| 96 | 3 | [agibot-release-category-01-data-entry](../../wiki/overview/agibot-release-category-01-data-entry.md) | 1/3 → 3/3 |
| 97 | 3 | [agibot-release-category-03-world-model](../../wiki/overview/agibot-release-category-03-world-model.md) | 1/3 → 3/3 |
| 98 | 3 | [agibot-release-category-04-execution-vla](../../wiki/overview/agibot-release-category-04-execution-vla.md) | 1/3 → 3/3 |
| 99 | 3 | [agibot-release-category-06-application-delivery](../../wiki/overview/agibot-release-category-06-application-delivery.md) | 2/3 → 3/3 |
| 100 | 3 | [embodied-wm-route-model-building](../../wiki/overview/embodied-wm-route-model-building.md) | 2/3 → 3/3 |
| 102 | 3 | [iros-2026-six-trends-technology-map](../../wiki/overview/iros-2026-six-trends-technology-map.md) | 1/3 → 3/3 |
| 112 | 2 | [777gegewu-comsol-mcp](../../wiki/entities/777gegewu-comsol-mcp.md) | 2/3 → 3/3 |
| 113 | 2 | [agibot-aimdk-x2](../../wiki/entities/agibot-aimdk-x2.md) | 2/3 → 3/3 |
| 114 | 2 | [astra-games](../../wiki/entities/astra-games.md) | 2/3 → 3/3 |
| 115 | 2 | [atlas-os](../../wiki/entities/atlas-os.md) | 1/3 → 3/3 |
| 116 | 2 | [axis-robotics](../../wiki/entities/axis-robotics.md) | 1/3 → 3/3 |
| 117 | 2 | [beckhoff-ssc](../../wiki/entities/beckhoff-ssc.md) | 2/3 → 3/3 |
| 118 | 2 | [bootloops](../../wiki/entities/bootloops.md) | 1/3 → 3/3 |
| 119 | 2 | [cai-aa-cae-agent-hub](../../wiki/entities/cai-aa-cae-agent-hub.md) | 2/3 → 3/3 |
| 120 | 2 | [claude-code-game-studios](../../wiki/entities/claude-code-game-studios.md) | 1/3 → 3/3 |
| 122 | 2 | [cn-os-daimon-infinity](../../wiki/entities/cn-os-daimon-infinity.md) | 2/3 → 3/3 |
| 123 | 2 | [cn-os-engineai-gmr](../../wiki/entities/cn-os-engineai-gmr.md) | 2/3 → 3/3 |
| 124 | 2 | [cn-os-fastumi-camera](../../wiki/entities/cn-os-fastumi-camera.md) | 2/3 → 3/3 |
| 125 | 2 | [cn-os-geoflowslam](../../wiki/entities/cn-os-geoflowslam.md) | 2/3 → 3/3 |
| 126 | 2 | [cn-os-hy-embodied](../../wiki/entities/cn-os-hy-embodied.md) | 2/3 → 3/3 |
| 127 | 2 | [cn-os-leisaac](../../wiki/entities/cn-os-leisaac.md) | 2/3 → 3/3 |
| 128 | 2 | [cn-os-lejulab-deploy](../../wiki/entities/cn-os-lejulab-deploy.md) | 2/3 → 3/3 |
| 129 | 2 | [cn-os-lite3-rl-deploy](../../wiki/entities/cn-os-lite3-rl-deploy.md) | 2/3 → 3/3 |
| 130 | 2 | [cn-os-mini-pi-plus-beyondmimic](../../wiki/entities/cn-os-mini-pi-plus-beyondmimic.md) | 2/3 → 3/3 |
| 131 | 2 | [cn-os-open-aoe](../../wiki/entities/cn-os-open-aoe.md) | 2/3 → 3/3 |
| 132 | 2 | [cn-os-rdk-model-zoo](../../wiki/entities/cn-os-rdk-model-zoo.md) | 2/3 → 3/3 |
| 133 | 2 | [cn-os-robomind-dataset-utils](../../wiki/entities/cn-os-robomind-dataset-utils.md) | 2/3 → 3/3 |
| 134 | 2 | [cn-os-spatiallm](../../wiki/entities/cn-os-spatiallm.md) | 2/3 → 3/3 |
| 135 | 2 | [cn-os-wuji-hand-teleop](../../wiki/entities/cn-os-wuji-hand-teleop.md) | 2/3 → 3/3 |
| 136 | 2 | [cn-os-xr-1](../../wiki/entities/cn-os-xr-1.md) | 2/3 → 3/3 |
| 137 | 2 | [copilotkit-openmuse](../../wiki/entities/copilotkit-openmuse.md) | 1/3 → 3/3 |
| 138 | 2 | [csml-rpi-foam-agent](../../wiki/entities/csml-rpi-foam-agent.md) | 2/3 → 3/3 |
| 139 | 2 | [cyclo-control](../../wiki/entities/cyclo-control.md) | 1/3 → 3/3 |
| 141 | 2 | [ecat-servo](../../wiki/entities/ecat-servo.md) | 2/3 → 3/3 |
| 142 | 2 | [eflesh](../../wiki/entities/eflesh.md) | 1/3 → 3/3 |
| 143 | 2 | [encos-hunter130](../../wiki/entities/encos-hunter130.md) | 2/3 → 3/3 |
| 145 | 2 | [gchen19-ankusdrive](../../wiki/entities/gchen19-ankusdrive.md) | 2/3 → 3/3 |
| 146 | 2 | [grit-deploy-onboard-g1](../../wiki/entities/grit-deploy-onboard-g1.md) | 1/3 → 3/3 |
| 147 | 2 | [grit-v0-0-1](../../wiki/entities/grit-v0-0-1.md) | 1/3 → 3/3 |
| 148 | 2 | [hnuvv-openfoam-cfd-codexskill](../../wiki/entities/hnuvv-openfoam-cfd-codexskill.md) | 2/3 → 3/3 |
| 149 | 2 | [hongwenwang36-eng-ansys-workbench-mcp](../../wiki/entities/hongwenwang36-eng-ansys-workbench-mcp.md) | 2/3 → 3/3 |
| 150 | 2 | [jackhan-feapvision-mujoco-deployment](../../wiki/entities/jackhan-feapvision-mujoco-deployment.md) | 1/3 → 3/3 |
| 151 | 2 | [kickcat](../../wiki/entities/kickcat.md) | 2/3 → 3/3 |
| 152 | 2 | [kimimgo-viznoir](../../wiki/entities/kimimgo-viznoir.md) | 2/3 → 3/3 |
| 153 | 2 | [knewnothing-git-ansys-mcp-server](../../wiki/entities/knewnothing-git-ansys-mcp-server.md) | 2/3 → 3/3 |
| 154 | 2 | [lenet5](../../wiki/entities/lenet5.md) | 2/3 → 3/3 |
| 155 | 2 | [livetalking](../../wiki/entities/livetalking.md) | 1/3 → 3/3 |
| 156 | 2 | [miaooo0000oooo-freecad-automation-skill](../../wiki/entities/miaooo0000oooo-freecad-automation-skill.md) | 2/3 → 3/3 |
| 157 | 2 | [mimo-v2-6](../../wiki/entities/mimo-v2-6.md) | 1/3 → 3/3 |
| 158 | 2 | [muscle-supermimic](../../wiki/entities/muscle-supermimic.md) | 1/3 → 3/3 |
| 159 | 2 | [natural-disasters-abyssal](../../wiki/entities/natural-disasters-abyssal.md) | 2/3 → 3/3 |
| 160 | 2 | [open-duck-reference-motion-generator](../../wiki/entities/open-duck-reference-motion-generator.md) | 1/3 → 3/3 |
| 161 | 2 | [opensml](../../wiki/entities/opensml.md) | 2/3 → 3/3 |
| 162 | 2 | [otto-diy-biped](../../wiki/entities/otto-diy-biped.md) | 1/3 → 3/3 |
| 165 | 2 | [paper-acro](../../wiki/entities/paper-acro.md) | 1/3 → 3/3 |
| 166 | 2 | [paper-act-lam](../../wiki/entities/paper-act-lam.md) | 2/3 → 3/3 |
| 167 | 2 | [paper-adahvla](../../wiki/entities/paper-adahvla.md) | 1/3 → 3/3 |
| 168 | 2 | [paper-ae-vla-arm-wise-compositional](../../wiki/entities/paper-ae-vla-arm-wise-compositional.md) | 1/3 → 3/3 |
| 170 | 2 | [paper-akule-sparse-interaction-diffusion](../../wiki/entities/paper-akule-sparse-interaction-diffusion.md) | 1/3 → 3/3 |
| 171 | 2 | [paper-anytime-gtmp](../../wiki/entities/paper-anytime-gtmp.md) | 2/3 → 3/3 |
| 172 | 2 | [paper-art-vla-on-the-fly-tool-use](../../wiki/entities/paper-art-vla-on-the-fly-tool-use.md) | 1/3 → 3/3 |
| 173 | 2 | [paper-astronex-world-1](../../wiki/entities/paper-astronex-world-1.md) | 1/3 → 3/3 |
| 174 | 2 | [paper-autonomous-bricklaying-boston-dynamics-spot](../../wiki/entities/paper-autonomous-bricklaying-boston-dynamics-spot.md) | 1/3 → 3/3 |
| 175 | 2 | [paper-autopso](../../wiki/entities/paper-autopso.md) | 2/3 → 3/3 |
| 176 | 2 | [paper-birdriver](../../wiki/entities/paper-birdriver.md) | 1/3 → 3/3 |
| 177 | 2 | [paper-bkmbd-koopman-diffusion](../../wiki/entities/paper-bkmbd-koopman-diffusion.md) | 1/3 → 3/3 |
| 178 | 2 | [paper-brace-yourself-environmental-bracing](../../wiki/entities/paper-brace-yourself-environmental-bracing.md) | 1/3 → 3/3 |
| 179 | 2 | [paper-brickcraft-duo](../../wiki/entities/paper-brickcraft-duo.md) | 1/3 → 3/3 |
| 180 | 2 | [paper-bundled-contact-gradients](../../wiki/entities/paper-bundled-contact-gradients.md) | 1/3 → 3/3 |
| 181 | 2 | [paper-cando-residual-rl](../../wiki/entities/paper-cando-residual-rl.md) | 1/3 → 3/3 |
| 182 | 2 | [paper-cartesian-hand-linear-fingers](../../wiki/entities/paper-cartesian-hand-linear-fingers.md) | 1/3 → 3/3 |
| 183 | 2 | [paper-cfg-policy-unified-diffusion-policy](../../wiki/entities/paper-cfg-policy-unified-diffusion-policy.md) | 1/3 → 3/3 |
| 184 | 2 | [paper-chronos-policy-physical-time](../../wiki/entities/paper-chronos-policy-physical-time.md) | 2/3 → 3/3 |
| 185 | 2 | [paper-closed-loop-ocean-sampling](../../wiki/entities/paper-closed-loop-ocean-sampling.md) | 1/3 → 3/3 |
| 186 | 2 | [paper-cnp-flow-conditional-source-distribution](../../wiki/entities/paper-cnp-flow-conditional-source-distribution.md) | 1/3 → 3/3 |
| 187 | 2 | [paper-co-evolving-harness-models](../../wiki/entities/paper-co-evolving-harness-models.md) | 2/3 → 3/3 |
| 188 | 2 | [paper-confal-wm](../../wiki/entities/paper-confal-wm.md) | 1/3 → 3/3 |
| 189 | 2 | [paper-contact-constrained-joint-offset-calibration](../../wiki/entities/paper-contact-constrained-joint-offset-calibration.md) | 2/3 → 3/3 |
| 190 | 2 | [paper-contact-uan](../../wiki/entities/paper-contact-uan.md) | 1/3 → 3/3 |
| 192 | 2 | [paper-corematch](../../wiki/entities/paper-corematch.md) | 1/3 → 3/3 |
| 193 | 2 | [paper-cosmo](../../wiki/entities/paper-cosmo.md) | 1/3 → 3/3 |
| 194 | 2 | [paper-cps4all](../../wiki/entities/paper-cps4all.md) | 2/3 → 3/3 |
| 195 | 2 | [paper-csf-contextual-safety-filter](../../wiki/entities/paper-csf-contextual-safety-filter.md) | 2/3 → 3/3 |
| 196 | 2 | [paper-ctp](../../wiki/entities/paper-ctp.md) | 1/3 → 3/3 |
| 197 | 2 | [paper-cuarms](../../wiki/entities/paper-cuarms.md) | 1/3 → 3/3 |
| 198 | 2 | [paper-curaeval](../../wiki/entities/paper-curaeval.md) | 1/3 → 3/3 |
| 199 | 2 | [paper-dash-da-vinci-adapter](../../wiki/entities/paper-dash-da-vinci-adapter.md) | 1/3 → 3/3 |
| 201 | 2 | [paper-devgru](../../wiki/entities/paper-devgru.md) | 1/3 → 3/3 |
| 202 | 2 | [paper-deworldsg](../../wiki/entities/paper-deworldsg.md) | 2/3 → 3/3 |
| 203 | 2 | [paper-dex-phd-handheld-data-collection](../../wiki/entities/paper-dex-phd-handheld-data-collection.md) | 1/3 → 3/3 |
| 204 | 2 | [paper-dexmv](../../wiki/entities/paper-dexmv.md) | 1/3 → 3/3 |
| 205 | 2 | [paper-dexsafe](../../wiki/entities/paper-dexsafe.md) | 1/3 → 3/3 |
| 206 | 2 | [paper-dexsuite](../../wiki/entities/paper-dexsuite.md) | 1/3 → 3/3 |
| 207 | 2 | [paper-df-expense](../../wiki/entities/paper-df-expense.md) | 1/3 → 3/3 |
| 208 | 2 | [paper-differentiable-contact-legged](../../wiki/entities/paper-differentiable-contact-legged.md) | 1/3 → 3/3 |
| 209 | 2 | [paper-diffusion-vla](../../wiki/entities/paper-diffusion-vla.md) | 1/3 → 3/3 |
| 210 | 2 | [paper-dissect-vla-post-training](../../wiki/entities/paper-dissect-vla-post-training.md) | 1/3 → 3/3 |
| 211 | 2 | [paper-dreamcan-sparse-visual-planning](../../wiki/entities/paper-dreamcan-sparse-visual-planning.md) | 2/3 → 3/3 |
| 212 | 2 | [paper-dreamhand](../../wiki/entities/paper-dreamhand.md) | 1/3 → 3/3 |
| 213 | 2 | [paper-dsp-supervised-play](../../wiki/entities/paper-dsp-supervised-play.md) | 1/3 → 3/3 |
| 214 | 2 | [paper-dual-process-motion-planning](../../wiki/entities/paper-dual-process-motion-planning.md) | 1/3 → 3/3 |
| 215 | 2 | [paper-emerge-policy](../../wiki/entities/paper-emerge-policy.md) | 1/3 → 3/3 |
| 216 | 2 | [paper-energy-based-policy-orchestration](../../wiki/entities/paper-energy-based-policy-orchestration.md) | 1/3 → 3/3 |
| 217 | 2 | [paper-esp-energy-score-policy](../../wiki/entities/paper-esp-energy-score-policy.md) | 1/3 → 3/3 |
| 218 | 2 | [paper-expressive-robotic-pianist](../../wiki/entities/paper-expressive-robotic-pianist.md) | 1/3 → 3/3 |
| 219 | 2 | [paper-fastharness-experience-driven-review-scheduling](../../wiki/entities/paper-fastharness-experience-driven-review-scheduling.md) | 1/3 → 3/3 |
| 220 | 2 | [paper-feature-level-lfd-prompt-detection-nao](../../wiki/entities/paper-feature-level-lfd-prompt-detection-nao.md) | 1/3 → 3/3 |
| 221 | 2 | [paper-feijoa](../../wiki/entities/paper-feijoa.md) | 1/3 → 3/3 |
| 222 | 2 | [paper-fixanything](../../wiki/entities/paper-fixanything.md) | 1/3 → 3/3 |
| 223 | 2 | [paper-fly-by-code-aerial-manipulation](../../wiki/entities/paper-fly-by-code-aerial-manipulation.md) | 2/3 → 3/3 |
| 224 | 2 | [paper-fmp-motion-priors](../../wiki/entities/paper-fmp-motion-priors.md) | 1/3 → 3/3 |
| 225 | 2 | [paper-foci-policy](../../wiki/entities/paper-foci-policy.md) | 1/3 → 3/3 |
| 226 | 2 | [paper-forcetwin](../../wiki/entities/paper-forcetwin.md) | 2/3 → 3/3 |
| 227 | 2 | [paper-forceu-vla](../../wiki/entities/paper-forceu-vla.md) | 1/3 → 3/3 |
| 228 | 2 | [paper-forgetmimic](../../wiki/entities/paper-forgetmimic.md) | 1/3 → 3/3 |
| 229 | 2 | [paper-foundation4d](../../wiki/entities/paper-foundation4d.md) | 2/3 → 3/3 |
| 230 | 2 | [paper-freespeed](../../wiki/entities/paper-freespeed.md) | 1/3 → 3/3 |
| 231 | 2 | [paper-g1-compliant-surface-standup](../../wiki/entities/paper-g1-compliant-surface-standup.md) | 2/3 → 3/3 |
| 232 | 2 | [paper-gains](../../wiki/entities/paper-gains.md) | 1/3 → 3/3 |
| 233 | 2 | [paper-gamehorizon-suite](../../wiki/entities/paper-gamehorizon-suite.md) | 2/3 → 3/3 |
| 234 | 2 | [paper-gaussian-is-enough-flow-matching-priors](../../wiki/entities/paper-gaussian-is-enough-flow-matching-priors.md) | 1/3 → 3/3 |
| 235 | 2 | [paper-gensight](../../wiki/entities/paper-gensight.md) | 1/3 → 3/3 |
| 236 | 2 | [paper-geovla](../../wiki/entities/paper-geovla.md) | 1/3 → 3/3 |
| 237 | 2 | [paper-gestadapt](../../wiki/entities/paper-gestadapt.md) | 2/3 → 3/3 |
| 239 | 2 | [paper-gigabrain-0-7](../../wiki/entities/paper-gigabrain-0-7.md) | 1/3 → 3/3 |
| 240 | 2 | [paper-gm-loco](../../wiki/entities/paper-gm-loco.md) | 2/3 → 3/3 |
| 241 | 2 | [paper-go-with-the-track](../../wiki/entities/paper-go-with-the-track.md) | 1/3 → 3/3 |
| 242 | 2 | [paper-goaldex](../../wiki/entities/paper-goaldex.md) | 1/3 → 3/3 |
| 243 | 2 | [paper-graft](../../wiki/entities/paper-graft.md) | 1/3 → 3/3 |
| 244 | 2 | [paper-grip](../../wiki/entities/paper-grip.md) | 2/3 → 3/3 |
| 245 | 2 | [paper-gripper-magbot](../../wiki/entities/paper-gripper-magbot.md) | 1/3 → 3/3 |
| 246 | 2 | [paper-groot-drifting-action-head](../../wiki/entities/paper-groot-drifting-action-head.md) | 2/3 → 3/3 |
| 247 | 2 | [paper-groundanything](../../wiki/entities/paper-groundanything.md) | 2/3 → 3/3 |
| 248 | 2 | [paper-gsbr](../../wiki/entities/paper-gsbr.md) | 1/3 → 3/3 |
| 249 | 2 | [paper-gta-2](../../wiki/entities/paper-gta-2.md) | 1/3 → 3/3 |
| 250 | 2 | [paper-guild](../../wiki/entities/paper-guild.md) | 1/3 → 3/3 |
| 251 | 2 | [paper-h2rbench](../../wiki/entities/paper-h2rbench.md) | 1/3 → 3/3 |
| 252 | 2 | [paper-handedit](../../wiki/entities/paper-handedit.md) | 1/3 → 3/3 |
| 253 | 2 | [paper-higennto-noise-space-optimization](../../wiki/entities/paper-higennto-noise-space-optimization.md) | 1/3 → 3/3 |
| 254 | 2 | [paper-hint2](../../wiki/entities/paper-hint2.md) | 2/3 → 3/3 |
| 255 | 2 | [paper-hlo-amp](../../wiki/entities/paper-hlo-amp.md) | 2/3 → 3/3 |
| 256 | 2 | [paper-hop-horizon-optimal-trajectory-planning](../../wiki/entities/paper-hop-horizon-optimal-trajectory-planning.md) | 1/3 → 3/3 |
| 257 | 2 | [paper-hs-ddp-legged](../../wiki/entities/paper-hs-ddp-legged.md) | 2/3 → 3/3 |
| 258 | 2 | [paper-huge-humanoid-vla](../../wiki/entities/paper-huge-humanoid-vla.md) | 1/3 → 3/3 |
| 259 | 2 | [paper-human-to-robot-transfer-via-vla-bridging](../../wiki/entities/paper-human-to-robot-transfer-via-vla-bridging.md) | 1/3 → 3/3 |
| 260 | 2 | [paper-i3l](../../wiki/entities/paper-i3l.md) | 1/3 → 3/3 |
| 261 | 2 | [paper-iflax](../../wiki/entities/paper-iflax.md) | 1/3 → 3/3 |
| 262 | 2 | [paper-imed-multi-endoscope-dataset](../../wiki/entities/paper-imed-multi-endoscope-dataset.md) | 1/3 → 3/3 |
| 263 | 2 | [paper-immiscible-diffusion-policy](../../wiki/entities/paper-immiscible-diffusion-policy.md) | 1/3 → 3/3 |
| 264 | 2 | [paper-instruction2act](../../wiki/entities/paper-instruction2act.md) | 1/3 → 3/3 |
| 265 | 2 | [paper-irwoz-2](../../wiki/entities/paper-irwoz-2.md) | 1/3 → 3/3 |
| 266 | 2 | [paper-jeplo](../../wiki/entities/paper-jeplo.md) | 1/3 → 3/3 |
| 267 | 2 | [paper-just-between-us](../../wiki/entities/paper-just-between-us.md) | 1/3 → 3/3 |
| 268 | 2 | [paper-knowbody](../../wiki/entities/paper-knowbody.md) | 1/3 → 3/3 |
| 269 | 2 | [paper-lamda-tsr](../../wiki/entities/paper-lamda-tsr.md) | 2/3 → 3/3 |
| 270 | 2 | [paper-laparoscopic-state-to-vision-policy-distillation](../../wiki/entities/paper-laparoscopic-state-to-vision-policy-distillation.md) | 1/3 → 3/3 |
| 271 | 2 | [paper-latent-noise-representation-bridging](../../wiki/entities/paper-latent-noise-representation-bridging.md) | 1/3 → 3/3 |
| 272 | 2 | [paper-law](../../wiki/entities/paper-law.md) | 2/3 → 3/3 |
| 273 | 2 | [paper-legnav-calf](../../wiki/entities/paper-legnav-calf.md) | 2/3 → 3/3 |
| 275 | 2 | [paper-logiv](../../wiki/entities/paper-logiv.md) | 1/3 → 3/3 |
| 277 | 2 | [paper-maniskillformer](../../wiki/entities/paper-maniskillformer.md) | 1/3 → 3/3 |
| 278 | 2 | [paper-mavp](../../wiki/entities/paper-mavp.md) | 1/3 → 3/3 |
| 279 | 2 | [paper-memforest](../../wiki/entities/paper-memforest.md) | 1/3 → 3/3 |
| 280 | 2 | [paper-mhpc](../../wiki/entities/paper-mhpc.md) | 2/3 → 3/3 |
| 281 | 2 | [paper-mmau](../../wiki/entities/paper-mmau.md) | 1/3 → 3/3 |
| 282 | 2 | [paper-modpack](../../wiki/entities/paper-modpack.md) | 1/3 → 3/3 |
| 283 | 2 | [paper-molmospaces-commonsense](../../wiki/entities/paper-molmospaces-commonsense.md) | 1/3 → 3/3 |
| 284 | 2 | [paper-motion-as-prompt](../../wiki/entities/paper-motion-as-prompt.md) | 2/3 → 3/3 |
| 285 | 2 | [paper-motionjepa](../../wiki/entities/paper-motionjepa.md) | 2/3 → 3/3 |
| 286 | 2 | [paper-muldp](../../wiki/entities/paper-muldp.md) | 2/3 → 3/3 |
| 287 | 2 | [paper-mulligan-performance-guided-data-collection](../../wiki/entities/paper-mulligan-performance-guided-data-collection.md) | 1/3 → 3/3 |
| 288 | 2 | [paper-muse-multisensory-continual-learning](../../wiki/entities/paper-muse-multisensory-continual-learning.md) | 1/3 → 3/3 |
| 289 | 2 | [paper-network-design-reproducible](../../wiki/entities/paper-network-design-reproducible.md) | 1/3 → 3/3 |
| 290 | 2 | [paper-neurovla](../../wiki/entities/paper-neurovla.md) | 2/3 → 3/3 |
| 291 | 2 | [paper-nidar](../../wiki/entities/paper-nidar.md) | 1/3 → 3/3 |
| 292 | 2 | [paper-nit-trajmamba](../../wiki/entities/paper-nit-trajmamba.md) | 1/3 → 3/3 |
| 294 | 2 | [paper-omnidex](../../wiki/entities/paper-omnidex.md) | 1/3 → 3/3 |
| 296 | 2 | [paper-omnimanip](../../wiki/entities/paper-omnimanip.md) | 1/3 → 3/3 |
| 297 | 2 | [paper-one-policy-many-styles-preference-aggregation](../../wiki/entities/paper-one-policy-many-styles-preference-aggregation.md) | 1/3 → 3/3 |
| 298 | 2 | [paper-one-step-euler-integration-flow-matching-policies](../../wiki/entities/paper-one-step-euler-integration-flow-matching-policies.md) | 1/3 → 3/3 |
| 299 | 2 | [paper-online-sim2real-closed-loop-modeling](../../wiki/entities/paper-online-sim2real-closed-loop-modeling.md) | 1/3 → 3/3 |
| 300 | 2 | [paper-open-world-robot-autonomy](../../wiki/entities/paper-open-world-robot-autonomy.md) | 1/3 → 3/3 |
| 301 | 2 | [paper-openeai-vla](../../wiki/entities/paper-openeai-vla.md) | 1/3 → 3/3 |
| 302 | 2 | [paper-optisight-embodied-navigation](../../wiki/entities/paper-optisight-embodied-navigation.md) | 1/3 → 3/3 |
| 303 | 2 | [paper-orthoskillvla](../../wiki/entities/paper-orthoskillvla.md) | 1/3 → 3/3 |
| 304 | 2 | [paper-pace-insertion](../../wiki/entities/paper-pace-insertion.md) | 1/3 → 3/3 |
| 305 | 2 | [paper-pact-hrc-action-admission](../../wiki/entities/paper-pact-hrc-action-admission.md) | 1/3 → 3/3 |
| 307 | 2 | [paper-pakt](../../wiki/entities/paper-pakt.md) | 1/3 → 3/3 |
| 308 | 2 | [paper-paper2agent](../../wiki/entities/paper-paper2agent.md) | 1/3 → 3/3 |
| 309 | 2 | [paper-pccdiffuser](../../wiki/entities/paper-pccdiffuser.md) | 1/3 → 3/3 |
| 310 | 2 | [paper-peel-disassembly](../../wiki/entities/paper-peel-disassembly.md) | 2/3 → 3/3 |
| 311 | 2 | [paper-phase-conditioned-loco-manipulation](../../wiki/entities/paper-phase-conditioned-loco-manipulation.md) | 1/3 → 3/3 |
| 312 | 2 | [paper-phyfilter](../../wiki/entities/paper-phyfilter.md) | 2/3 → 3/3 |
| 313 | 2 | [paper-physimcode-physics-video-to-code](../../wiki/entities/paper-physimcode-physics-video-to-code.md) | 1/3 → 3/3 |
| 314 | 2 | [paper-pilot-visual-subgoal-world-model-planning](../../wiki/entities/paper-pilot-visual-subgoal-world-model-planning.md) | 1/3 → 3/3 |
| 315 | 2 | [paper-pixel-umi](../../wiki/entities/paper-pixel-umi.md) | 1/3 → 3/3 |
| 316 | 2 | [paper-pixel](../../wiki/entities/paper-pixel.md) | 1/3 → 3/3 |
| 317 | 2 | [paper-plat-sparse-keyframe-tracking](../../wiki/entities/paper-plat-sparse-keyframe-tracking.md) | 1/3 → 3/3 |
| 318 | 2 | [paper-player-1](../../wiki/entities/paper-player-1.md) | 2/3 → 3/3 |
| 321 | 2 | [paper-polyumi](../../wiki/entities/paper-polyumi.md) | 1/3 → 3/3 |
| 322 | 2 | [paper-practical-causal-framework-for-mobile-robots](../../wiki/entities/paper-practical-causal-framework-for-mobile-robots.md) | 1/3 → 3/3 |
| 323 | 2 | [paper-prede](../../wiki/entities/paper-prede.md) | 1/3 → 3/3 |
| 324 | 2 | [paper-progress-probes-p2-vla-runtime-monitoring](../../wiki/entities/paper-progress-probes-p2-vla-runtime-monitoring.md) | 1/3 → 3/3 |
| 325 | 2 | [paper-propra-fingertip-anchoring](../../wiki/entities/paper-propra-fingertip-anchoring.md) | 1/3 → 3/3 |
| 326 | 2 | [paper-puffin-world](../../wiki/entities/paper-puffin-world.md) | 2/3 → 3/3 |
| 327 | 2 | [paper-qbd-vla](../../wiki/entities/paper-qbd-vla.md) | 1/3 → 3/3 |
| 328 | 2 | [paper-r2s-eval](../../wiki/entities/paper-r2s-eval.md) | 1/3 → 3/3 |
| 329 | 2 | [paper-racap](../../wiki/entities/paper-racap.md) | 1/3 → 3/3 |
| 330 | 2 | [paper-rain-region-aware-interaction-networks](../../wiki/entities/paper-rain-region-aware-interaction-networks.md) | 1/3 → 3/3 |
| 331 | 2 | [paper-raipal](../../wiki/entities/paper-raipal.md) | 1/3 → 3/3 |
| 332 | 2 | [paper-rarl-robust-adversarial-rl](../../wiki/entities/paper-rarl-robust-adversarial-rl.md) | 1/3 → 3/3 |
| 333 | 2 | [paper-rcl-2410-21845-precise-and-dexterous-robotic-manipulation-via-h](../../wiki/entities/paper-rcl-2410-21845-precise-and-dexterous-robotic-manipulation-via-h.md) | 1/3 → 3/3 |
| 334 | 2 | [paper-rcl-2505-23171-robotransfer-controllable-geometry-consistent-vi](../../wiki/entities/paper-rcl-2505-23171-robotransfer-controllable-geometry-consistent-vi.md) | 1/3 → 3/3 |
| 335 | 2 | [paper-rebarsim](../../wiki/entities/paper-rebarsim.md) | 1/3 → 3/3 |
| 336 | 2 | [paper-recal-collision-aware-wbc](../../wiki/entities/paper-recal-collision-aware-wbc.md) | 1/3 → 3/3 |
| 337 | 2 | [paper-rememberwhereyouwalk](../../wiki/entities/paper-rememberwhereyouwalk.md) | 1/3 → 3/3 |
| 338 | 2 | [paper-research-swarm-cheating-whistleblowing](../../wiki/entities/paper-research-swarm-cheating-whistleblowing.md) | 2/3 → 3/3 |
| 339 | 2 | [paper-retrieve-to-act](../../wiki/entities/paper-retrieve-to-act.md) | 1/3 → 3/3 |
| 340 | 2 | [paper-rho](../../wiki/entities/paper-rho.md) | 2/3 → 3/3 |
| 341 | 2 | [paper-robo-dopamine-2](../../wiki/entities/paper-robo-dopamine-2.md) | 1/3 → 3/3 |
| 342 | 2 | [paper-roboassist](../../wiki/entities/paper-roboassist.md) | 2/3 → 3/3 |
| 344 | 2 | [paper-roboauto](../../wiki/entities/paper-roboauto.md) | 1/3 → 3/3 |
| 345 | 2 | [paper-robocombine-combinatorial-generalization](../../wiki/entities/paper-robocombine-combinatorial-generalization.md) | 1/3 → 3/3 |
| 346 | 2 | [paper-roboskill](../../wiki/entities/paper-roboskill.md) | 1/3 → 3/3 |
| 347 | 2 | [paper-robot-group-joining](../../wiki/entities/paper-robot-group-joining.md) | 1/3 → 3/3 |
| 348 | 2 | [paper-robot-watchdog-object-graph-failure-detection](../../wiki/entities/paper-robot-watchdog-object-graph-failure-detection.md) | 2/3 → 3/3 |
| 349 | 2 | [paper-robotok](../../wiki/entities/paper-robotok.md) | 1/3 → 3/3 |
| 350 | 2 | [paper-rollback-world-model](../../wiki/entities/paper-rollback-world-model.md) | 2/3 → 3/3 |
| 351 | 2 | [paper-routelt](../../wiki/entities/paper-routelt.md) | 1/3 → 3/3 |
| 352 | 2 | [paper-rtnav](../../wiki/entities/paper-rtnav.md) | 2/3 → 3/3 |
| 353 | 2 | [paper-s-agent-2](../../wiki/entities/paper-s-agent-2.md) | 1/3 → 3/3 |
| 354 | 2 | [paper-safeloop-vla-rollback](../../wiki/entities/paper-safeloop-vla-rollback.md) | 1/3 → 3/3 |
| 355 | 2 | [paper-same-action-different-outcome-cloth](../../wiki/entities/paper-same-action-different-outcome-cloth.md) | 1/3 → 3/3 |
| 356 | 2 | [paper-sear](../../wiki/entities/paper-sear.md) | 1/3 → 3/3 |
| 357 | 2 | [paper-seed-umi](../../wiki/entities/paper-seed-umi.md) | 1/3 → 3/3 |
| 358 | 2 | [paper-self-distilling-future-video-representations-wam](../../wiki/entities/paper-self-distilling-future-video-representations-wam.md) | 1/3 → 3/3 |
| 359 | 2 | [paper-sensorimotor-alignment](../../wiki/entities/paper-sensorimotor-alignment.md) | 1/3 → 3/3 |
| 360 | 2 | [paper-shape-servoing-deformable-objects-tutorial-part1](../../wiki/entities/paper-shape-servoing-deformable-objects-tutorial-part1.md) | 1/3 → 3/3 |
| 361 | 2 | [paper-shape-servoing-tutorial-part-ii](../../wiki/entities/paper-shape-servoing-tutorial-part-ii.md) | 1/3 → 3/3 |
| 362 | 2 | [paper-skatenav-passive-wheel-quadruped-skating](../../wiki/entities/paper-skatenav-passive-wheel-quadruped-skating.md) | 1/3 → 3/3 |
| 363 | 2 | [paper-skeleton-grounded-latent-action-model](../../wiki/entities/paper-skeleton-grounded-latent-action-model.md) | 1/3 → 3/3 |
| 364 | 2 | [paper-skillweave](../../wiki/entities/paper-skillweave.md) | 1/3 → 3/3 |
| 365 | 2 | [paper-sonic-k1](../../wiki/entities/paper-sonic-k1.md) | 1/3 → 3/3 |
| 366 | 2 | [paper-sonoworld](../../wiki/entities/paper-sonoworld.md) | 1/3 → 3/3 |
| 367 | 2 | [paper-spark-vln](../../wiki/entities/paper-spark-vln.md) | 2/3 → 3/3 |
| 368 | 2 | [paper-sparsetobody](../../wiki/entities/paper-sparsetobody.md) | 2/3 → 3/3 |
| 369 | 2 | [paper-spatial-umi-dream](../../wiki/entities/paper-spatial-umi-dream.md) | 1/3 → 3/3 |
| 370 | 2 | [paper-stay-seated](../../wiki/entities/paper-stay-seated.md) | 1/3 → 3/3 |
| 371 | 2 | [paper-streampi](../../wiki/entities/paper-streampi.md) | 1/3 → 3/3 |
| 372 | 2 | [paper-strucphysvideo](../../wiki/entities/paper-strucphysvideo.md) | 1/3 → 3/3 |
| 374 | 2 | [paper-t-wla-slow-vision-fast-touch](../../wiki/entities/paper-t-wla-slow-vision-fast-touch.md) | 1/3 → 3/3 |
| 375 | 2 | [paper-tdmpc-temporal-difference-model-predictive-control](../../wiki/entities/paper-tdmpc-temporal-difference-model-predictive-control.md) | 1/3 → 3/3 |
| 376 | 2 | [paper-temporalflow-vla](../../wiki/entities/paper-temporalflow-vla.md) | 1/3 → 3/3 |
| 377 | 2 | [paper-test-time-intelligence-survey](../../wiki/entities/paper-test-time-intelligence-survey.md) | 1/3 → 3/3 |
| 378 | 2 | [paper-text2motion](../../wiki/entities/paper-text2motion.md) | 1/3 → 3/3 |
| 379 | 2 | [paper-timelens](../../wiki/entities/paper-timelens.md) | 1/3 → 3/3 |
| 380 | 2 | [paper-touch-jepa](../../wiki/entities/paper-touch-jepa.md) | 1/3 → 3/3 |
| 381 | 2 | [paper-toward-humanoid-robots-in-construction](../../wiki/entities/paper-toward-humanoid-robots-in-construction.md) | 2/3 → 3/3 |
| 382 | 2 | [paper-trace-wam](../../wiki/entities/paper-trace-wam.md) | 1/3 → 3/3 |
| 384 | 2 | [paper-ttt-rm-residual-memory](../../wiki/entities/paper-ttt-rm-residual-memory.md) | 1/3 → 3/3 |
| 385 | 2 | [paper-ultratext-bench](../../wiki/entities/paper-ultratext-bench.md) | 1/3 → 3/3 |
| 386 | 2 | [paper-uniflowwam-semantics-4d-geometry-world-action-model](../../wiki/entities/paper-uniflowwam-semantics-4d-geometry-world-action-model.md) | 1/3 → 3/3 |
| 387 | 2 | [paper-unipart](../../wiki/entities/paper-unipart.md) | 1/3 → 3/3 |
| 388 | 2 | [paper-v-simba](../../wiki/entities/paper-v-simba.md) | 2/3 → 3/3 |
| 389 | 2 | [paper-validation-loss-vs-real-robot-success](../../wiki/entities/paper-validation-loss-vs-real-robot-success.md) | 1/3 → 3/3 |
| 390 | 2 | [paper-versatile-jumping-action-residuals](../../wiki/entities/paper-versatile-jumping-action-residuals.md) | 1/3 → 3/3 |
| 391 | 2 | [paper-vicar-contact-aware-video-imitation](../../wiki/entities/paper-vicar-contact-aware-video-imitation.md) | 1/3 → 3/3 |
| 392 | 2 | [paper-viserdex](../../wiki/entities/paper-viserdex.md) | 1/3 → 3/3 |
| 393 | 2 | [paper-watch-recall-act-concurrent-streams](../../wiki/entities/paper-watch-recall-act-concurrent-streams.md) | 1/3 → 3/3 |
| 395 | 2 | [paper-wheel-motion-uncertainty-degeneracy-aware-lio](../../wiki/entities/paper-wheel-motion-uncertainty-degeneracy-aware-lio.md) | 1/3 → 3/3 |
| 396 | 2 | [paper-world-action-agent-rehearsal](../../wiki/entities/paper-world-action-agent-rehearsal.md) | 1/3 → 3/3 |
| 397 | 2 | [paper-world-t3](../../wiki/entities/paper-world-t3.md) | 1/3 → 3/3 |
| 398 | 2 | [paper-worldline-action-driven-visual-simulation](../../wiki/entities/paper-worldline-action-driven-visual-simulation.md) | 1/3 → 3/3 |
| 399 | 2 | [paper-wovr-plus](../../wiki/entities/paper-wovr-plus.md) | 1/3 → 3/3 |
| 400 | 2 | [paper-wrap-wrench-aware-assembly](../../wiki/entities/paper-wrap-wrench-aware-assembly.md) | 1/3 → 3/3 |
| 401 | 2 | [paper-zeva-ego](../../wiki/entities/paper-zeva-ego.md) | 1/3 → 3/3 |
| 402 | 2 | [paper-zyt-world](../../wiki/entities/paper-zyt-world.md) | 2/3 → 3/3 |
| 403 | 2 | [parol6-source-robotics](../../wiki/entities/parol6-source-robotics.md) | 2/3 → 3/3 |
| 404 | 2 | [physical-intelligence-pi-api](../../wiki/entities/physical-intelligence-pi-api.md) | 2/3 → 3/3 |
| 405 | 2 | [picolab](../../wiki/entities/picolab.md) | 1/3 → 3/3 |
| 406 | 2 | [qm-control](../../wiki/entities/qm-control.md) | 2/3 → 3/3 |
| 407 | 2 | [repo-go2-backflip](../../wiki/entities/repo-go2-backflip.md) | 2/3 → 3/3 |
| 408 | 2 | [robotics-bench](../../wiki/entities/robotics-bench.md) | 2/3 → 3/3 |
| 409 | 2 | [scimate-ai-hpc-skills](../../wiki/entities/scimate-ai-hpc-skills.md) | 2/3 → 3/3 |
| 410 | 2 | [sduwby-ansysagent](../../wiki/entities/sduwby-ansysagent.md) | 2/3 → 3/3 |
| 411 | 2 | [seed2-0](../../wiki/entities/seed2-0.md) | 2/3 → 3/3 |
| 412 | 2 | [sharpa-ae01-data-glove](../../wiki/entities/sharpa-ae01-data-glove.md) | 2/3 → 3/3 |
| 413 | 2 | [sharpadex](../../wiki/entities/sharpadex.md) | 2/3 → 3/3 |
| 415 | 2 | [solidcraft](../../wiki/entities/solidcraft.md) | 1/3 → 3/3 |
| 416 | 2 | [svd-ai-lab-sim-plugin-openfoam](../../wiki/entities/svd-ai-lab-sim-plugin-openfoam.md) | 2/3 → 3/3 |
| 417 | 2 | [telekinesis-rlbotics](../../wiki/entities/telekinesis-rlbotics.md) | 1/3 → 3/3 |
| 418 | 2 | [tessalabs-space-freecad-mcp](../../wiki/entities/tessalabs-space-freecad-mcp.md) | 2/3 → 3/3 |
| 419 | 2 | [text2mujoco](../../wiki/entities/text2mujoco.md) | 2/3 → 3/3 |
| 420 | 2 | [towr-trajectory-optimization](../../wiki/entities/towr-trajectory-optimization.md) | 1/3 → 3/3 |
| 421 | 2 | [twj011-openfoam-agent-skills](../../wiki/entities/twj011-openfoam-agent-skills.md) | 2/3 → 3/3 |
| 422 | 2 | [unitree-guide](../../wiki/entities/unitree-guide.md) | 2/3 → 3/3 |
| 423 | 2 | [vlnverse](../../wiki/entities/vlnverse.md) | 2/3 → 3/3 |
| 424 | 2 | [webworn-openfoam-mcp-server](../../wiki/entities/webworn-openfoam-mcp-server.md) | 2/3 → 3/3 |
| 425 | 2 | [where2place](../../wiki/entities/where2place.md) | 2/3 → 3/3 |
| 426 | 2 | [wzyn20051216-solidworks-automation-skill](../../wiki/entities/wzyn20051216-solidworks-automation-skill.md) | 2/3 → 3/3 |
| 427 | 2 | [xlerobot](../../wiki/entities/xlerobot.md) | 1/3 → 3/3 |
| 428 | 2 | [ode-solving-methods](../../wiki/formalizations/ode-solving-methods.md) | 2/3 → 3/3 |
| 430 | 2 | [embodied-papers-2026-10-15-31-digest-map](../../wiki/overview/embodied-papers-2026-10-15-31-digest-map.md) | 1/3 → 3/3 |
| 432 | 2 | [embodied-wm-route-learning](../../wiki/overview/embodied-wm-route-learning.md) | 2/3 → 3/3 |
| 433 | 2 | [humanoid-motion-control-framework-outlook](../../wiki/overview/humanoid-motion-control-framework-outlook.md) | 1/3 → 3/3 |
| 434 | 2 | [humanoid-motion-control-trends](../../wiki/overview/humanoid-motion-control-trends.md) | 1/3 → 3/3 |
| 436 | 2 | [paper-notebook-category-02-motion-retargeting](../../wiki/overview/paper-notebook-category-02-motion-retargeting.md) | 1/3 → 3/3 |
| 438 | 2 | [robot-opensource-algorithms-compendium-wechat](../../wiki/overview/robot-opensource-algorithms-compendium-wechat.md) | 1/3 → 3/3 |
| 441 | 2 | [zhixing-microduck-primer-part4-rust-runtime-onnx](../../wiki/overview/zhixing-microduck-primer-part4-rust-runtime-onnx.md) | 2/3 → 3/3 |
| 442 | 2 | [embodied-six-routes-survey-lineage](../../wiki/queries/embodied-six-routes-survey-lineage.md) | 2/3 → 3/3 |
| 444 | 2 | [lightnav-0-blog-references-deep-read](../../wiki/queries/lightnav-0-blog-references-deep-read.md) | 2/3 → 3/3 |
| 445 | 2 | [multimodal-fusion-tricks](../../wiki/queries/multimodal-fusion-tricks.md) | 2/3 → 3/3 |
| 450 | 1 | [3d-model-anything](../../wiki/entities/3d-model-anything.md) | 1/3 → 3/3 |
| 451 | 1 | [abhinavbwj-claude-skills-for-computational-designers](../../wiki/entities/abhinavbwj-claude-skills-for-computational-designers.md) | 2/3 → 3/3 |
| 452 | 1 | [agentplay](../../wiki/entities/agentplay.md) | 2/3 → 3/3 |
| 454 | 1 | [alti3-stk-mcp](../../wiki/entities/alti3-stk-mcp.md) | 2/3 → 3/3 |
| 455 | 1 | [apexdrive-ai](../../wiki/entities/apexdrive-ai.md) | 2/3 → 3/3 |
| 456 | 1 | [artisan](../../wiki/entities/artisan.md) | 1/3 → 3/3 |
| 458 | 1 | [audio8-tts](../../wiki/entities/audio8-tts.md) | 1/3 → 3/3 |
| 459 | 1 | [aws-physical-ai-toolchain](../../wiki/entities/aws-physical-ai-toolchain.md) | 1/3 → 3/3 |
| 460 | 1 | [bambot](../../wiki/entities/bambot.md) | 1/3 → 3/3 |
| 461 | 1 | [behavior-robot-suite](../../wiki/entities/behavior-robot-suite.md) | 1/3 → 3/3 |
| 462 | 1 | [book-to-skill](../../wiki/entities/book-to-skill.md) | 1/3 → 3/3 |
| 463 | 1 | [cadcraft](../../wiki/entities/cadcraft.md) | 1/3 → 3/3 |
| 464 | 1 | [cartwheel-comic](../../wiki/entities/cartwheel-comic.md) | 1/3 → 3/3 |
| 465 | 1 | [cherryecat](../../wiki/entities/cherryecat.md) | 2/3 → 3/3 |
| 466 | 1 | [claude-for-legal](../../wiki/entities/claude-for-legal.md) | 1/3 → 3/3 |
| 467 | 1 | [cn-os-abot-3dworld](../../wiki/entities/cn-os-abot-3dworld.md) | 2/3 → 3/3 |
| 468 | 1 | [cn-os-abot-claw](../../wiki/entities/cn-os-abot-claw.md) | 2/3 → 3/3 |
| 469 | 1 | [cn-os-abot-explorer](../../wiki/entities/cn-os-abot-explorer.md) | 2/3 → 3/3 |
| 470 | 1 | [cn-os-agibot-d1-edu-ultra](../../wiki/entities/cn-os-agibot-d1-edu-ultra.md) | 2/3 → 3/3 |
| 471 | 1 | [cn-os-agibot-d1-max](../../wiki/entities/cn-os-agibot-d1-max.md) | 2/3 → 3/3 |
| 472 | 1 | [cn-os-airbot-play-hardware](../../wiki/entities/cn-os-airbot-play-hardware.md) | 2/3 → 3/3 |
| 473 | 1 | [cn-os-alicia-d-vlm-grasp](../../wiki/entities/cn-os-alicia-d-vlm-grasp.md) | 2/3 → 3/3 |
| 474 | 1 | [cn-os-aloha-agilex](../../wiki/entities/cn-os-aloha-agilex.md) | 2/3 → 3/3 |
| 475 | 1 | [cn-os-astranav-memory](../../wiki/entities/cn-os-astranav-memory.md) | 2/3 → 3/3 |
| 476 | 1 | [cn-os-astranav-world](../../wiki/entities/cn-os-astranav-world.md) | 2/3 → 3/3 |
| 477 | 1 | [cn-os-astribot-descriptions](../../wiki/entities/cn-os-astribot-descriptions.md) | 2/3 → 3/3 |
| 478 | 1 | [cn-os-astribot-simulation](../../wiki/entities/cn-os-astribot-simulation.md) | 2/3 → 3/3 |
| 479 | 1 | [cn-os-atom-locomotion-deploy](../../wiki/entities/cn-os-atom-locomotion-deploy.md) | 2/3 → 3/3 |
| 480 | 1 | [cn-os-atom-locomotion-training](../../wiki/entities/cn-os-atom-locomotion-training.md) | 2/3 → 3/3 |
| 481 | 1 | [cn-os-being-m0](../../wiki/entities/cn-os-being-m0.md) | 2/3 → 3/3 |
| 482 | 1 | [cn-os-bip3d](../../wiki/entities/cn-os-bip3d.md) | 2/3 → 3/3 |
| 484 | 1 | [cn-os-bumblebee](../../wiki/entities/cn-os-bumblebee.md) | 2/3 → 3/3 |
| 485 | 1 | [cn-os-ce-nav](../../wiki/entities/cn-os-ce-nav.md) | 2/3 → 3/3 |
| 486 | 1 | [cn-os-chain-of-action](../../wiki/entities/cn-os-chain-of-action.md) | 2/3 → 3/3 |
| 487 | 1 | [cn-os-chengling-pwm](../../wiki/entities/cn-os-chengling-pwm.md) | 2/3 → 3/3 |
| 488 | 1 | [cn-os-data-tools](../../wiki/entities/cn-os-data-tools.md) | 2/3 → 3/3 |
| 489 | 1 | [cn-os-deep-robotics-simulation](../../wiki/entities/cn-os-deep-robotics-simulation.md) | 2/3 → 3/3 |
| 490 | 1 | [cn-os-deep-robotics-teleoperate](../../wiki/entities/cn-os-deep-robotics-teleoperate.md) | 2/3 → 3/3 |
| 491 | 1 | [cn-os-deepthinkvla](../../wiki/entities/cn-os-deepthinkvla.md) | 2/3 → 3/3 |
| 492 | 1 | [cn-os-dexrobot-ecosystem](../../wiki/entities/cn-os-dexrobot-ecosystem.md) | 2/3 → 3/3 |
| 493 | 1 | [cn-os-electronic-skin-ml](../../wiki/entities/cn-os-electronic-skin-ml.md) | 2/3 → 3/3 |
| 495 | 1 | [cn-os-embodied-skill-kit](../../wiki/entities/cn-os-embodied-skill-kit.md) | 2/3 → 3/3 |
| 496 | 1 | [cn-os-embodylink](../../wiki/entities/cn-os-embodylink.md) | 2/3 → 3/3 |
| 497 | 1 | [cn-os-emgfilters](../../wiki/entities/cn-os-emgfilters.md) | 2/3 → 3/3 |
| 498 | 1 | [cn-os-fast-livo2-deep-robotics](../../wiki/entities/cn-os-fast-livo2-deep-robotics.md) | 2/3 → 3/3 |
| 499 | 1 | [cn-os-fastumi-data-conversion](../../wiki/entities/cn-os-fastumi-data-conversion.md) | 2/3 → 3/3 |
| 500 | 1 | [cn-os-fastumi-data-platform-web](../../wiki/entities/cn-os-fastumi-data-platform-web.md) | 2/3 → 3/3 |
| 501 | 1 | [cn-os-fastumi-ego](../../wiki/entities/cn-os-fastumi-ego.md) | 2/3 → 3/3 |
| 502 | 1 | [cn-os-fourier-lab](../../wiki/entities/cn-os-fourier-lab.md) | 2/3 → 3/3 |
| 503 | 1 | [cn-os-genisom-vln](../../wiki/entities/cn-os-genisom-vln.md) | 2/3 → 3/3 |
| 504 | 1 | [cn-os-ghrc-evaluation-2026](../../wiki/entities/cn-os-ghrc-evaluation-2026.md) | 2/3 → 3/3 |
| 505 | 1 | [cn-os-gr-mg](../../wiki/entities/cn-os-gr-mg.md) | 2/3 → 3/3 |
| 506 | 1 | [cn-os-gr00t-agilex](../../wiki/entities/cn-os-gr00t-agilex.md) | 2/3 → 3/3 |
| 507 | 1 | [cn-os-hi-dynamic-control](../../wiki/entities/cn-os-hi-dynamic-control.md) | 2/3 → 3/3 |
| 509 | 1 | [cn-os-kinect-teleoperate](../../wiki/entities/cn-os-kinect-teleoperate.md) | 2/3 → 3/3 |
| 510 | 1 | [cn-os-kuavo-data-challenge](../../wiki/entities/cn-os-kuavo-data-challenge.md) | 2/3 → 3/3 |
| 511 | 1 | [cn-os-kuavo-ros-opensource](../../wiki/entities/cn-os-kuavo-ros-opensource.md) | 2/3 → 3/3 |
| 512 | 1 | [cn-os-leftarmmotionsolver](../../wiki/entities/cn-os-leftarmmotionsolver.md) | 2/3 → 3/3 |
| 513 | 1 | [cn-os-leju-gmr](../../wiki/entities/cn-os-leju-gmr.md) | 2/3 → 3/3 |
| 514 | 1 | [cn-os-lejulab-train](../../wiki/entities/cn-os-lejulab-train.md) | 2/3 → 3/3 |
| 516 | 1 | [cn-os-lite3-navigation](../../wiki/entities/cn-os-lite3-navigation.md) | 2/3 → 3/3 |
| 517 | 1 | [cn-os-livelybot-pi-rl-baseline](../../wiki/entities/cn-os-livelybot-pi-rl-baseline.md) | 2/3 → 3/3 |
| 518 | 1 | [cn-os-loongmarathonnav](../../wiki/entities/cn-os-loongmarathonnav.md) | 2/3 → 3/3 |
| 519 | 1 | [cn-os-magicbot-gen1-pi0-demo](../../wiki/entities/cn-os-magicbot-gen1-pi0-demo.md) | 2/3 → 3/3 |
| 520 | 1 | [cn-os-magicbot-mimic](../../wiki/entities/cn-os-magicbot-mimic.md) | 2/3 → 3/3 |
| 521 | 1 | [cn-os-magiclab-deploy](../../wiki/entities/cn-os-magiclab-deploy.md) | 2/3 → 3/3 |
| 522 | 1 | [cn-os-magiclab-gmr](../../wiki/entities/cn-os-magiclab-gmr.md) | 2/3 → 3/3 |
| 523 | 1 | [cn-os-magiclab-rl-lab](../../wiki/entities/cn-os-magiclab-rl-lab.md) | 2/3 → 3/3 |
| 525 | 1 | [cn-os-mini-pi-plus-amp](../../wiki/entities/cn-os-mini-pi-plus-amp.md) | 2/3 → 3/3 |
| 526 | 1 | [cn-os-mini-pi-plus-pbhc](../../wiki/entities/cn-os-mini-pi-plus-pbhc.md) | 2/3 → 3/3 |
| 527 | 1 | [cn-os-minicpm-robot](../../wiki/entities/cn-os-minicpm-robot.md) | 2/3 → 3/3 |
| 529 | 1 | [cn-os-multimotortcpapi](../../wiki/entities/cn-os-multimotortcpapi.md) | 2/3 → 3/3 |
| 530 | 1 | [cn-os-oglove-ros2-pkg](../../wiki/entities/cn-os-oglove-ros2-pkg.md) | 2/3 → 3/3 |
| 531 | 1 | [cn-os-omninav](../../wiki/entities/cn-os-omninav.md) | 2/3 → 3/3 |
| 533 | 1 | [cn-os-open-robot-descriptions](../../wiki/entities/cn-os-open-robot-descriptions.md) | 2/3 → 3/3 |
| 534 | 1 | [cn-os-openpi-agilex](../../wiki/entities/cn-os-openpi-agilex.md) | 2/3 → 3/3 |
| 535 | 1 | [cn-os-pelican-vl](../../wiki/entities/cn-os-pelican-vl.md) | 2/3 → 3/3 |
| 536 | 1 | [cn-os-pelican-vla-0-5](../../wiki/entities/cn-os-pelican-vla-0-5.md) | 2/3 → 3/3 |
| 537 | 1 | [cn-os-pikaanyarm](../../wiki/entities/cn-os-pikaanyarm.md) | 2/3 → 3/3 |
| 538 | 1 | [cn-os-px-omnisharing-dataprocess-kit](../../wiki/entities/cn-os-px-omnisharing-dataprocess-kit.md) | 2/3 → 3/3 |
| 539 | 1 | [cn-os-rlpf](../../wiki/entities/cn-os-rlpf.md) | 2/3 → 3/3 |
| 541 | 1 | [cn-os-robo-valuerl](../../wiki/entities/cn-os-robo-valuerl.md) | 2/3 → 3/3 |
| 542 | 1 | [cn-os-robocore](../../wiki/entities/cn-os-robocore.md) | 2/3 → 3/3 |
| 543 | 1 | [cn-os-robocup-demo](../../wiki/entities/cn-os-robocup-demo.md) | 2/3 → 3/3 |
| 544 | 1 | [cn-os-robomind-sim](../../wiki/entities/cn-os-robomind-sim.md) | 2/3 → 3/3 |
| 545 | 1 | [cn-os-roboorchardcore](../../wiki/entities/cn-os-roboorchardcore.md) | 2/3 → 3/3 |
| 546 | 1 | [cn-os-roboorchardsim](../../wiki/entities/cn-os-roboorchardsim.md) | 2/3 → 3/3 |
| 547 | 1 | [cn-os-robosplatter](../../wiki/entities/cn-os-robosplatter.md) | 2/3 → 3/3 |
| 548 | 1 | [cn-os-robot-dev-config](../../wiki/entities/cn-os-robot-dev-config.md) | 2/3 → 3/3 |
| 549 | 1 | [cn-os-robot-training-cases](../../wiki/entities/cn-os-robot-training-cases.md) | 2/3 → 3/3 |
| 550 | 1 | [cn-os-roh-gen2-firmware](../../wiki/entities/cn-os-roh-gen2-firmware.md) | 2/3 → 3/3 |
| 551 | 1 | [cn-os-ros2ti5dualarmmanipulation](../../wiki/entities/cn-os-ros2ti5dualarmmanipulation.md) | 2/3 → 3/3 |
| 552 | 1 | [cn-os-rtr](../../wiki/entities/cn-os-rtr.md) | 2/3 → 3/3 |
| 553 | 1 | [cn-os-rxbrain-1-0](../../wiki/entities/cn-os-rxbrain-1-0.md) | 2/3 → 3/3 |

## 尚未升满的原因

- 第 55 名 [paper-robust-autonomous-navigation-mini-cheetah-vision](../../wiki/entities/paper-robust-autonomous-navigation-mini-cheetah-vision.md)：MIT Biomimetics Lab 和 DOI 10.1109/IROS45743.2020.9340701 给出该 IROS 论文摘要及书目信息；未取得确切同篇全文，现有 MIT 硕士论文和同组 ICRA 论文并非此版。
- 第 101 名 [humanoid-motion-intelligence-day2-locomotion-motion-priors](../../wiki/overview/humanoid-motion-intelligence-day2-locomotion-motion-priors.md)：站内保留据 32 页 PDF 归纳的阅读脉络和逐篇入口，未检得该篇 PDF 正文；不把论文入口当作作者 Day 2 全文。
- 第 103 名 [karpathy-asd-ste100-llm-outputs](../../wiki/overview/karpathy-asd-ste100-llm-outputs.md)：作者原帖公开抓取未成功，机器之心编译稿仅有摘要归档，未将 ASD 标准文档当作该帖子全文。
- 第 104 名 [senlanke-weekly-2026-09-14-18-technology-map](../../wiki/overview/senlanke-weekly-2026-09-14-18-technology-map.md)：两篇原始落盘各仅 9 行元信息；公众号访问未得完整正文。
- 第 105 名 [senlanke-weekly-2026-09-21-25-technology-map](../../wiki/overview/senlanke-weekly-2026-09-21-25-technology-map.md)：人形四足篇有 444 行原始归档，但同页要求的 Manipulation 15 篇原始落盘只有 5 行，未获该篇全文。
- 第 106 名 [zhixing-microduck-primer-part2-play-without-code](../../wiki/overview/zhixing-microduck-primer-part2-play-without-code.md)：第 2 篇体验只保留专辑入口和整理稿；找到的是第 4 篇原始落盘，不能作为本篇的全文。
- 第 107 名 [zhixing-microduck-primer-part3a-cloud-gpu-ppo-training](../../wiki/overview/zhixing-microduck-primer-part3a-cloud-gpu-ppo-training.md)：第 3 篇上部云训练只保留专辑入口和整理稿；找到的是第 4 篇原始落盘，不能作为本篇的全文。
- 第 108 名 [zhixing-microduck-primer-part3b-ppo-logs-onnx-export](../../wiki/overview/zhixing-microduck-primer-part3b-ppo-logs-onnx-export.md)：第 3 篇下部导出只保留专辑入口和整理稿；找到的是第 4 篇原始落盘，不能作为本篇的全文。
- 第 109 名 [numerical-optimization-method-selection](../../wiki/queries/numerical-optimization-method-selection.md)：Holland 与 Koza 的作者原文已分别有记录；PSO 文档混合不完整原稿与后续实现，数值优化课程只确认大纲，相关分支尚不能按同一范围标全。
- 第 110 名 [locomotion-rl-vs-manipulation-learning-stack](../../wiki/comparisons/locomotion-rl-vs-manipulation-learning-stack.md)：公众号原刊本次访问不可用，存档仅保留选型整理；未拿到深蓝具身智能第 12 篇完整正文。
- 第 111 名 [open-source-humanoid-reproduction-gate](../../wiki/concepts/open-source-humanoid-reproduction-gate.md)：公众号原发页不可访问，本地归档为短摘录，不能完整核对作者三层复现门禁和工时例据。
- 第 121 名 [cloudflare-security-audit-skill](../../wiki/entities/cloudflare-security-audit-skill.md)：现有原文的重点是代理化漏洞发现和可复用多阶段审计工作流；本批不展开该实现、复现实验或升级此页，保留原评分。
- 第 140 名 [dbhl-whole-body-loco](../../wiki/entities/paper-notebook-humanoid-whole-body-locomotion-on-narrow-terrain.md)：官方项目确认 arXiv:2502.17219，库内已有同一论文正式详情 paper-notebook-humanoid-whole-body-locomotion-on-narrow-terrain；项目端仍 Code Coming Soon，未发现独立发布的可审计对象。
- 第 144 名 [ethercat-virtual-slave-sim](../../wiki/entities/ethercat-virtual-slave-sim.md)：原文章列出两个近似名字但均未给独立仓库，KickCAT 自带模拟是已知同类，不能把功能相似的其他仓库错认作原条目。
- 第 163 名 [ouscar-ou-autostar](../../wiki/entities/ouscar-ou-autostar.md)：官方预览 README 存在，但核心构建由 Windows 二进制提供，无法核对 STAR-CCM+ 操作执行链；维持既有证据边界。
- 第 164 名 [painode-332-eurekanvidia](../../wiki/entities/paper-eureka-llm-reward-design.md)：旧 PAI 清单行与已有 Eureka 正式论文节点 paper-eureka-llm-reward-design 指同一论文 arXiv:2310.12931；避免将清单指针再次作为独立项目提升。
- 第 169 名 [paper-ai-scientists-last-exam](../../wiki/entities/paper-ai-scientists-last-exam.md)：官方项目包含模拟及湿实验两个范围；既有原文档未提供可逐页解析论文核验记录，未将代码文档当成全文，不升级。
- 第 191 名 [paper-convergent-binocular-stereo](../../wiki/entities/paper-convergent-binocular-stereo.md)：AAAS 的 DOI 正文跳门、PubMed 仅摘要；约克大学作者公开的是相关学位论文而非同一正式论文，暂不替代。
- 第 200 名 [paper-data-augmented-adaptive-oscillators](../../wiki/entities/paper-data-augmented-adaptive-oscillators.md)：IEEE DOI、作者单位官方报道和 Portsmouth 元信息能够定位同篇，但未取得可读取正文的方法和验证页，仍保留原始边界。
- 第 238 名 [paper-ghosttac](../../wiki/entities/paper-ghosttac.md)：原文为针对触觉传感链的攻击研究；本轮不扩写实际攻击或复现机制，保留原分。
- 第 274 名 [paper-loco-manip-161-126-n126](../../wiki/entities/paper-notebook-hand-eye-autonomous-delivery-learning-humanoid-n.md)：Stanford 项目与论文均确认 HEAD 规范 arXiv:2508.03068，当前节点与已有 paper-notebook-hand-eye-autonomous-delivery-learning-humanoid-n.md 重复；本轮不重复抬分。
- 第 276 名 [paper-mabel](../../wiki/entities/paper-mabel.md)：论文原文已取得，但实体仍标明公开固件/仿真/学习源码调用链未完整核对，不解除 draft 封顶。
- 第 293 名 [paper-notebook-unitree-h1-whitepaper](../../wiki/entities/paper-notebook-unitree-h1-whitepaper.md)：厂商 H1/H1-2 产品规格页可定位，但尚无与节点所称“Whitepaper”完全对应的公开一手白皮书。
- 第 295 名 [paper-omniedu](../../wiki/entities/paper-omniedu.md)：同题 OmniEdu 正文可查，既有节点仍标 draft；模型、数据和对应完整复现入口未全部核对，本次保留原分。
- 第 306 名 [paper-padp-projection-legged-loco-manipulation](../../wiki/entities/paper-padp-projection-legged-loco-manipulation.md)：IEEE DOI 10.1109/LRA.2026.3734869 可定位，但这轮未取得可核对的作者或 IEEE 同篇全文；此前关联 arXiv 是其他论文。
- 第 319 名 [paper-point-it-strike-it](../../wiki/entities/paper-point-it-strike-it.md)：已核实是实验室柔性绳研究；既有详情含可用于复现定向高速打击的操作信息，因此本轮不扩写或升级该页。
- 第 320 名 [paper-policy-coverage-reliability](../../wiki/entities/paper-policy-coverage-reliability.md)：论文正文已定位，但本节点仍处草稿，配套评测与复现边界未充分核对，不解除 draft 封顶。
- 第 343 名 [paper-roboatom-atomic-action-supervision](../../wiki/entities/paper-roboatom-atomic-action-supervision.md)：取得作者全文，但节点仍标 draft，RoboAtom-Data / Bench 正式开放范围与端到端复现所需版本未完整复核，不解除封顶。
- 第 373 名 [paper-superdyno](../../wiki/entities/paper-superdyno.md)：已定位作者的 OpenReview 论文 FPgKt7bA8w 和内容哈希 PDF；官方 PDF 请求要求验证，出版索引仅摘要，未取得能核对全文的副本。
- 第 383 名 [paper-trapvla](../../wiki/entities/paper-trapvla.md)：原文主体为训练及评估经触发的有害机器人策略；不扩写或归档可帮助实施后门的操作内容，本轮保留评分。
- 第 394 名 [paper-wetrobo](../../wiki/entities/paper-wetrobo.md)：本轮不扩写自主适配湿实验步骤、工作流或实验材料；原节点未改。
- 第 414 名 [soem-qt](../../wiki/entities/soem-qt.md)：原文章只给出 soem-qt 名称，未定位仓库身份、版本及许可证。检索到 Ethercat-Lab、DynamicxEcatTool 与官方 SOEM 库，均不能证明是同一 Qt 封装，不以同类工具替代。
- 第 429 名 [ame-1-to-ame-2-technology-map](../../wiki/overview/ame-1-to-ame-2-technology-map.md)：公众号原文的仓内快照只有 29 行基本信息表与 7 条要点，无法核对完整文章正文及系统对照的限定条件。
- 第 431 名 [embodied-simulators-series-technology-map](../../wiki/overview/embodied-simulators-series-technology-map.md)：原作者总览的抓取明确丢失星标维度对照表，正文为结构化摘录，不以不同平台官方文档代替整篇横评。
- 第 435 名 [humanoid-motion-intelligence-day1-data-retargeting](../../wiki/overview/humanoid-motion-intelligence-day1-data-retargeting.md)：仓内为主题摘要和文献索引；未发现 Day 1 公众号完整原文，不能用同项目仓库首页替换文章。
- 第 437 名 [retargeting-vs-general-tracking-speedup-2026-11](../../wiki/overview/retargeting-vs-general-tracking-speedup-2026-11.md)：站内归档明示未通读文章涉及的 16 份全文，仅核对摘要页及代码入口；未发现所述公众号完整版。
- 第 439 名 [vision-3d-perception-reconstruction](../../wiki/overview/vision-3d-perception-reconstruction.md)：90 条独立一手链接仅初编且各来源明确未完成，地图处于草稿；不以几个样本总代替整个视觉研究地图。
- 第 440 名 [zhixing-microduck-primer-part1-zero-hardware-start](../../wiki/overview/zhixing-microduck-primer-part1-zero-hardware-start.md)：仓内为公众号导读与相邻合集，只有厂商 Microduck 的不同文本，迟未找到这篇 Part 1 完整原文。
- 第 443 名 [foundation-policy-for-humanoids](../../wiki/queries/foundation-policy-for-humanoids.md)：当前 rl_foundation_models 仅论文索引；可定位 RT-2 等独立原论文，但不足以完整核实本页的桌面、双臂、行走与全身多机体的对照及演示量阈值。
- 第 446 名 [optimization-software-selection](../../wiki/queries/optimization-software-selection.md)：课程 5.4 在当前来源只有「优化软件资源」标题，归档明示没有正式课程视频、讲义和代码。OSQP 与 acados 正式文档仅复核两个分支，不能代替整份多工具选型比较的一手基础。
- 第 447 名 [acp-supermimic-php](../../wiki/comparisons/acp-supermimic-php.md)：现为截图草稿；三项工作比较涉及不同任务、数据和成功定义，尚未完整核验三个同版论文和窗口配置。
- 第 448 名 [humanoid-joint-drive-control-framework](../../wiki/concepts/humanoid-joint-drive-control-framework.md)：现有完整一手材料仅覆盖特定 MIT 执行器与部分设备数字，公众号的 FOC／力矩／阻抗周期和故障例目前只有二手摘要。
- 第 449 名 [quarter-car-active-suspension-lqr-optimization](../../wiki/concepts/quarter-car-active-suspension-lqr-optimization.md)：公众号归档仅列结构与部分 RMS 数值；没有完整 MWORKS 模型、限值与仿真工况，同名四分之一车论文不能替代此案例。
- 第 453 名 [agibot-skillhand](../../wiki/entities/agibot-skillhand.md)：现有公开材料据公众号综述，未发现可固定版本的同款 SkillHand 原厂规格或实现正文；不是其他智元手产品的通用名称。
- 第 457 名 [ascend-quadruped](../../wiki/entities/ascend-quadruped.md)：已核对用户页所列 USC DRCL 仓库，未能取得可核查的官方 README/技术报告；不以转载的成本和轮足机构说法代替原文。
- 第 483 名 [cn-os-bipedal-robot](../../wiki/entities/cn-os-bipedal-robot.md)：官方 bipedal-robot README 的架构、安装与使用仍是模板占位，没有对应的完整技术说明。
- 第 494 名 [cn-os-embodied-ai-daily](../../wiki/entities/cn-os-embodied-ai-daily.md)：已尝试目录中 Embodied-AI-Daily 公开 GitHub 地址；未取得与该节点身份一致、可完整核对的维护者资料。
- 第 508 名 [cn-os-jaka-lumi](../../wiki/entities/cn-os-jaka-lumi.md)：GitHub 固定上游仅核实许可证，未取得 JAKA Lumi 的可信完整产品说明或公开 SDK 原文。
- 第 515 名 [cn-os-linkerhand-sim](../../wiki/entities/cn-os-linkerhand-sim.md)：所列 linkerhand-sim 官方地址未取得对应的文档文件；不以同组织其他 LinkerHand 项目的说明代替。
- 第 524 名 [cn-os-mechanical-arm-5-0-python](../../wiki/entities/cn-os-mechanical-arm-5-0-python.md)：上游 mechanical_arm_5_0_python 未提供可完整核对的入口文件；同一作者的机械臂 5.0 C++ SDK 不等同于目标 Python 仓库。
- 第 528 名 [cn-os-mobile-aloha-sim](../../wiki/entities/cn-os-mobile-aloha-sim.md)：agilexrobotics/mobile_aloha_sim 未取得确切完整 README 或模拟接口文档；同组织 aloha-agilex 及上游 Stanford Mobile ALOHA 属不同项目。
- 第 532 名 [cn-os-open-dog](../../wiki/entities/cn-os-open-dog.md)：open-dog 的官方入口返回的 README 自称 bipedal-robot，其架构、安装、使用仍是模板，不能用双足占位文档确认四足项目。
- 第 540 名 [cn-os-roban-model-and-sim](../../wiki/entities/cn-os-roban-model-and-sim.md)：roban_model_and_sim 上游未获得可核验的技术说明；不能用同组织 LejuLab-Train 或其它 Roban 训练任务替代资产项目。

原文与公开源码核对不等同于训练、仿真或实机跑通；仓库健康评分规则未变。
