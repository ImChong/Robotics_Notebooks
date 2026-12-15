# 按入链优先补齐下一批 200 个详情节点

**基线：** [`2ec0d822`](https://github.com/ImChong/Robotics_Notebooks/commit/2ec0d82235dbfc0b59fbaf1579d696d8e74cc054)。上一批 #4755 已合并；其 100 个升满项不重复计数，31 个已记载缺口不在此轮重复追查。

**排名口径：** 来自不同图谱节点的有向入链数，同一来源只计一次，降序；同分按路径。固定基线共有 9,230 个节点、82,266 条边，排除上一批已处理项后有 1,500 个候选未满分节点。核对到续批第 **213** 名，实际升满 **200** 个，另 **13** 项仍缺证据，保留评分。

[完整逐项 TSV](top-inbound-next200-health-2026-12-12.tsv)

## 实际升满

| 续批排名 | 入链 | 节点 | 评分变化 |
| ---: | ---: | --- | --- |
| 1 | 6 | [paper-sentis-khatib-icra-2006-whole-body-control-framework](../../wiki/entities/paper-sentis-khatib-icra-2006-whole-body-control-framework.md) | 1/3 → 3/3 |
| 2 | 6 | [paper-tramp-vision-assisted-bipedal-locomotion](../../wiki/entities/paper-tramp-vision-assisted-bipedal-locomotion.md) | 2/3 → 3/3 |
| 3 | 6 | [paper-turingvit](../../wiki/entities/paper-turingvit.md) | 2/3 → 3/3 |
| 4 | 6 | [paper-viloman](../../wiki/entities/paper-viloman.md) | 1/3 → 3/3 |
| 5 | 6 | [paper-wan-dancer](../../wiki/entities/paper-wan-dancer.md) | 2/3 → 3/3 |
| 6 | 6 | [paper-wid3r](../../wiki/entities/paper-wid3r.md) | 2/3 → 3/3 |
| 7 | 6 | [contact-predict-adapt-10-papers-technology-map](../../wiki/overview/contact-predict-adapt-10-papers-technology-map.md) | 1/3 → 3/3 |
| 8 | 6 | [embodied-infra-2026-panorama](../../wiki/overview/embodied-infra-2026-panorama.md) | 1/3 → 3/3 |
| 9 | 6 | [hub-contact-force-control](../../wiki/overview/hub-contact-force-control.md) | 1/3 → 3/3 |
| 10 | 6 | [humanoid-model-based-control-stack](../../wiki/overview/humanoid-model-based-control-stack.md) | 1/3 → 3/3 |
| 11 | 6 | [robot-control-paradigm-receding-horizon-ilc](../../wiki/overview/robot-control-paradigm-receding-horizon-ilc.md) | 2/3 → 3/3 |
| 12 | 6 | [motion-retargeting-three-routes-landscape](../../wiki/queries/motion-retargeting-three-routes-landscape.md) | 2/3 → 3/3 |
| 13 | 5 | [model-hardware-standard](../../wiki/concepts/model-hardware-standard.md) | 2/3 → 3/3 |
| 14 | 5 | [birdview](../../wiki/entities/birdview.md) | 1/3 → 3/3 |
| 15 | 5 | [cycloidal-quasi-direct-drive-actuator](../../wiki/entities/cycloidal-quasi-direct-drive-actuator.md) | 2/3 → 3/3 |
| 16 | 5 | [laplaceyoung-ansys-aedt-mcp](../../wiki/entities/laplaceyoung-ansys-aedt-mcp.md) | 2/3 → 3/3 |
| 17 | 5 | [mixamo](../../wiki/entities/mixamo.md) | 2/3 → 3/3 |
| 19 | 5 | [open-source-humanoid-brains](../../wiki/entities/open-source-humanoid-brains.md) | 2/3 → 3/3 |
| 20 | 5 | [paper-anytouch2](../../wiki/entities/paper-anytouch2.md) | 1/3 → 3/3 |
| 21 | 5 | [paper-artis-gripper](../../wiki/entities/paper-artis-gripper.md) | 1/3 → 3/3 |
| 22 | 5 | [paper-bench2dex](../../wiki/entities/paper-bench2dex.md) | 1/3 → 3/3 |
| 23 | 5 | [paper-causalvae-world-models](../../wiki/entities/paper-causalvae-world-models.md) | 1/3 → 3/3 |
| 24 | 5 | [paper-clap-cross-embodiment](../../wiki/entities/paper-clap-cross-embodiment.md) | 2/3 → 3/3 |
| 25 | 5 | [paper-contact-guided-exploration-locomanipulation](../../wiki/entities/paper-contact-guided-exploration-locomanipulation.md) | 2/3 → 3/3 |
| 26 | 5 | [paper-drivevlm](../../wiki/entities/paper-drivevlm.md) | 2/3 → 3/3 |
| 27 | 5 | [paper-ebert-nonlinear-normal-modes](../../wiki/entities/paper-ebert-nonlinear-normal-modes.md) | 2/3 → 3/3 |
| 28 | 5 | [paper-evolution-humanoid-locomotion-control](../../wiki/entities/paper-evolution-humanoid-locomotion-control.md) | 2/3 → 3/3 |
| 29 | 5 | [paper-fiatlux](../../wiki/entities/paper-fiatlux.md) | 2/3 → 3/3 |
| 30 | 5 | [paper-foldex-deformable-clothes-benchmark](../../wiki/entities/paper-foldex-deformable-clothes-benchmark.md) | 2/3 → 3/3 |
| 32 | 5 | [paper-kamino](../../wiki/entities/paper-kamino.md) | 2/3 → 3/3 |
| 33 | 5 | [paper-kino](../../wiki/entities/paper-kino.md) | 1/3 → 3/3 |
| 34 | 5 | [paper-kiwi-kinematic-interface-wild](../../wiki/entities/paper-kiwi-kinematic-interface-wild.md) | 2/3 → 3/3 |
| 35 | 5 | [paper-lightsplat](../../wiki/entities/paper-lightsplat.md) | 1/3 → 3/3 |
| 36 | 5 | [paper-mimicall](../../wiki/entities/paper-mimicall.md) | 1/3 → 3/3 |
| 37 | 5 | [paper-mistypilot](../../wiki/entities/paper-mistypilot.md) | 1/3 → 3/3 |
| 38 | 5 | [paper-notebook-ultra-unified-multimodal-control-for-autonomous](../../wiki/entities/paper-notebook-ultra-unified-multimodal-control-for-autonomous.md) | 1/3 → 3/3 |
| 39 | 5 | [paper-omniinteract-dual-humanoids](../../wiki/entities/paper-omniinteract-dual-humanoids.md) | 1/3 → 3/3 |
| 40 | 5 | [paper-pelican-sim](../../wiki/entities/paper-pelican-sim.md) | 1/3 → 3/3 |
| 41 | 5 | [paper-pi-r2](../../wiki/entities/paper-pi-r2.md) | 2/3 → 3/3 |
| 42 | 5 | [paper-pointcast-point-set-world-model](../../wiki/entities/paper-pointcast-point-set-world-model.md) | 1/3 → 3/3 |
| 43 | 5 | [paper-pot-vla](../../wiki/entities/paper-pot-vla.md) | 2/3 → 3/3 |
| 44 | 5 | [paper-reform-iclr-2026](../../wiki/entities/paper-reform-iclr-2026.md) | 2/3 → 3/3 |
| 45 | 5 | [paper-remac](../../wiki/entities/paper-remac.md) | 1/3 → 3/3 |
| 46 | 5 | [paper-reward-free-continual-adaptation-space](../../wiki/entities/paper-reward-free-continual-adaptation-space.md) | 2/3 → 3/3 |
| 47 | 5 | [paper-rolling-wam](../../wiki/entities/paper-rolling-wam.md) | 1/3 → 3/3 |
| 48 | 5 | [paper-sg-wam-semantic-guidance](../../wiki/entities/paper-sg-wam-semantic-guidance.md) | 2/3 → 3/3 |
| 49 | 5 | [paper-simple-evrgb-cal](../../wiki/entities/paper-simple-evrgb-cal.md) | 2/3 → 3/3 |
| 50 | 5 | [paper-sparsedrive](../../wiki/entities/paper-sparsedrive.md) | 2/3 → 3/3 |
| 51 | 5 | [paper-speedtuning](../../wiki/entities/paper-speedtuning.md) | 2/3 → 3/3 |
| 52 | 5 | [paper-star-vtla](../../wiki/entities/paper-star-vtla.md) | 1/3 → 3/3 |
| 53 | 5 | [paper-tapvid-mv](../../wiki/entities/paper-tapvid-mv.md) | 1/3 → 3/3 |
| 54 | 5 | [paper-vad-vectorized-scene](../../wiki/entities/paper-vad-vectorized-scene.md) | 2/3 → 3/3 |
| 55 | 5 | [paper-vam-value-as-memory](../../wiki/entities/paper-vam-value-as-memory.md) | 2/3 → 3/3 |
| 56 | 5 | [paper-x-mind](../../wiki/entities/paper-x-mind.md) | 2/3 → 3/3 |
| 57 | 5 | [paper-zeva](../../wiki/entities/paper-zeva.md) | 1/3 → 3/3 |
| 59 | 5 | [pi-physical-intelligence-layer](../../wiki/entities/pi-physical-intelligence-layer.md) | 2/3 → 3/3 |
| 60 | 5 | [refspatial](../../wiki/entities/refspatial.md) | 2/3 → 3/3 |
| 61 | 5 | [agibot-release-category-05-body-foundations](../../wiki/overview/agibot-release-category-05-body-foundations.md) | 2/3 → 3/3 |
| 63 | 5 | [hub-locomotion](../../wiki/overview/hub-locomotion.md) | 1/3 → 3/3 |
| 65 | 5 | [li-auto-machembodied-4-papers-technology-map](../../wiki/overview/li-auto-machembodied-4-papers-technology-map.md) | 1/3 → 3/3 |
| 67 | 5 | [robot-control-paradigm-hybrid-position-force](../../wiki/overview/robot-control-paradigm-hybrid-position-force.md) | 2/3 → 3/3 |
| 68 | 5 | [robot-control-paradigm-ml-driven-control](../../wiki/overview/robot-control-paradigm-ml-driven-control.md) | 2/3 → 3/3 |
| 70 | 5 | [control-architecture-comparison](../../wiki/queries/control-architecture-comparison.md) | 2/3 → 3/3 |
| 71 | 4 | [1348109517-abaqus-agent-skills](../../wiki/entities/1348109517-abaqus-agent-skills.md) | 2/3 → 3/3 |
| 72 | 4 | [armpro24-blip-cad-cae-copilot](../../wiki/entities/armpro24-blip-cad-cae-copilot.md) | 2/3 → 3/3 |
| 73 | 4 | [arnis](../../wiki/entities/arnis.md) | 1/3 → 3/3 |
| 74 | 4 | [aws-ec2-gpu](../../wiki/entities/aws-ec2-gpu.md) | 2/3 → 3/3 |
| 75 | 4 | [cad-1000-hours-dataset](../../wiki/entities/cad-1000-hours-dataset.md) | 2/3 → 3/3 |
| 76 | 4 | [carm-lerobot](../../wiki/entities/carm-lerobot.md) | 2/3 → 3/3 |
| 77 | 4 | [google-colab](../../wiki/entities/google-colab.md) | 2/3 → 3/3 |
| 78 | 4 | [jackhan-feap-mujoco-deployment](../../wiki/entities/jackhan-feap-mujoco-deployment.md) | 1/3 → 3/3 |
| 79 | 4 | [jackhan-yobotics-e3-algorithm-template](../../wiki/entities/jackhan-yobotics-e3-algorithm-template.md) | 1/3 → 3/3 |
| 80 | 4 | [legbot-lab](../../wiki/entities/legbot-lab.md) | 1/3 → 3/3 |
| 81 | 4 | [lerobot-humanoid](../../wiki/entities/lerobot-humanoid.md) | 2/3 → 3/3 |
| 82 | 4 | [llnl-paraview-mcp](../../wiki/entities/llnl-paraview-mcp.md) | 2/3 → 3/3 |
| 83 | 4 | [minimind](../../wiki/entities/minimind.md) | 1/3 → 3/3 |
| 84 | 4 | [motion-bricks-cpp](../../wiki/entities/motion-bricks-cpp.md) | 2/3 → 3/3 |
| 85 | 4 | [paper-action-upcycling](../../wiki/entities/paper-action-upcycling.md) | 2/3 → 3/3 |
| 86 | 4 | [paper-activefly-bench](../../wiki/entities/paper-activefly-bench.md) | 1/3 → 3/3 |
| 87 | 4 | [paper-adarobovlg](../../wiki/entities/paper-adarobovlg.md) | 1/3 → 3/3 |
| 88 | 4 | [paper-cmu-drive-v2v-vla](../../wiki/entities/paper-cmu-drive-v2v-vla.md) | 1/3 → 3/3 |
| 89 | 4 | [paper-copre-proprioceptive-contact](../../wiki/entities/paper-copre-proprioceptive-contact.md) | 1/3 → 3/3 |
| 90 | 4 | [paper-core-collaboration-role-experts](../../wiki/entities/paper-core-collaboration-role-experts.md) | 1/3 → 3/3 |
| 91 | 4 | [paper-deed](../../wiki/entities/paper-deed.md) | 2/3 → 3/3 |
| 92 | 4 | [paper-drivetransformer](../../wiki/entities/paper-drivetransformer.md) | 2/3 → 3/3 |
| 93 | 4 | [paper-dynhair](../../wiki/entities/paper-dynhair.md) | 1/3 → 3/3 |
| 94 | 4 | [paper-e05-geometry-world-action](../../wiki/entities/paper-e05-geometry-world-action.md) | 2/3 → 3/3 |
| 95 | 4 | [paper-elevate](../../wiki/entities/paper-elevate.md) | 1/3 → 3/3 |
| 96 | 4 | [paper-eneas](../../wiki/entities/paper-eneas.md) | 2/3 → 3/3 |
| 97 | 4 | [paper-fast-ecot](../../wiki/entities/paper-fast-ecot.md) | 2/3 → 3/3 |
| 98 | 4 | [paper-flatlab](../../wiki/entities/paper-flatlab.md) | 2/3 → 3/3 |
| 99 | 4 | [paper-flore](../../wiki/entities/paper-flore.md) | 1/3 → 3/3 |
| 100 | 4 | [paper-forcewam](../../wiki/entities/paper-forcewam.md) | 1/3 → 3/3 |
| 101 | 4 | [paper-gae-geometry-native-autoencoder](../../wiki/entities/paper-gae-geometry-native-autoencoder.md) | 2/3 → 3/3 |
| 102 | 4 | [paper-holi-world](../../wiki/entities/paper-holi-world.md) | 1/3 → 3/3 |
| 103 | 4 | [paper-holo-m](../../wiki/entities/paper-holo-m.md) | 2/3 → 3/3 |
| 104 | 4 | [paper-hotice](../../wiki/entities/paper-hotice.md) | 1/3 → 3/3 |
| 105 | 4 | [paper-hui360](../../wiki/entities/paper-hui360.md) | 2/3 → 3/3 |
| 106 | 4 | [paper-imagined-rollouts-kinematic-not-dynamic](../../wiki/entities/paper-imagined-rollouts-kinematic-not-dynamic.md) | 2/3 → 3/3 |
| 107 | 4 | [paper-instantmimic](../../wiki/entities/paper-instantmimic.md) | 1/3 → 3/3 |
| 108 | 4 | [paper-lit-latent-interface-training](../../wiki/entities/paper-lit-latent-interface-training.md) | 1/3 → 3/3 |
| 109 | 4 | [paper-llm-p](../../wiki/entities/paper-llm-p.md) | 1/3 → 3/3 |
| 110 | 4 | [paper-loco-manip-161-104-safeflow](../../wiki/entities/paper-loco-manip-161-104-safeflow.md) | 1/3 → 3/3 |
| 111 | 4 | [paper-lunadrive](../../wiki/entities/paper-lunadrive.md) | 2/3 → 3/3 |
| 112 | 4 | [paper-mamba-smolvla-expert](../../wiki/entities/paper-mamba-smolvla-expert.md) | 1/3 → 3/3 |
| 113 | 4 | [paper-mate-virtual-teleop](../../wiki/entities/paper-mate-virtual-teleop.md) | 1/3 → 3/3 |
| 114 | 4 | [paper-oat-ordered-action-tokenization](../../wiki/entities/paper-oat-ordered-action-tokenization.md) | 2/3 → 3/3 |
| 115 | 4 | [paper-peg-in-bench](../../wiki/entities/paper-peg-in-bench.md) | 1/3 → 3/3 |
| 116 | 4 | [paper-pgmt](../../wiki/entities/paper-pgmt.md) | 1/3 → 3/3 |
| 117 | 4 | [paper-qwm](../../wiki/entities/paper-qwm.md) | 1/3 → 3/3 |
| 118 | 4 | [paper-reki-vla-register-memory](../../wiki/entities/paper-reki-vla-register-memory.md) | 2/3 → 3/3 |
| 119 | 4 | [paper-reskill-residual-skill-policies](../../wiki/entities/paper-reskill-residual-skill-policies.md) | 1/3 → 3/3 |
| 120 | 4 | [paper-robodrop-vla-post-training](../../wiki/entities/paper-robodrop-vla-post-training.md) | 2/3 → 3/3 |
| 121 | 4 | [paper-robofoundry](../../wiki/entities/paper-robofoundry.md) | 2/3 → 3/3 |
| 122 | 4 | [paper-robresilience](../../wiki/entities/paper-robresilience.md) | 1/3 → 3/3 |
| 123 | 4 | [paper-rom-nav](../../wiki/entities/paper-rom-nav.md) | 1/3 → 3/3 |
| 124 | 4 | [paper-rxr](../../wiki/entities/paper-rxr.md) | 1/3 → 3/3 |
| 125 | 4 | [paper-senna](../../wiki/entities/paper-senna.md) | 2/3 → 3/3 |
| 126 | 4 | [paper-shac](../../wiki/entities/paper-shac.md) | 1/3 → 3/3 |
| 127 | 4 | [paper-smolvla-onnx-libero](../../wiki/entities/paper-smolvla-onnx-libero.md) | 1/3 → 3/3 |
| 128 | 4 | [paper-soccerbot-latent-motion-priors](../../wiki/entities/paper-soccerbot-latent-motion-priors.md) | 1/3 → 3/3 |
| 129 | 4 | [paper-sparkvla](../../wiki/entities/paper-sparkvla.md) | 1/3 → 3/3 |
| 130 | 4 | [paper-streaming-wam](../../wiki/entities/paper-streaming-wam.md) | 1/3 → 3/3 |
| 131 | 4 | [paper-sure-map](../../wiki/entities/paper-sure-map.md) | 2/3 → 3/3 |
| 132 | 4 | [paper-swap-humanoid-collision-avoidance](../../wiki/entities/paper-swap-humanoid-collision-avoidance.md) | 2/3 → 3/3 |
| 133 | 4 | [paper-tempowam](../../wiki/entities/paper-tempowam.md) | 1/3 → 3/3 |
| 134 | 4 | [paper-terrain-aware-ugv-dem-local-planning](../../wiki/entities/paper-terrain-aware-ugv-dem-local-planning.md) | 2/3 → 3/3 |
| 135 | 4 | [paper-trace-causal-memory](../../wiki/entities/paper-trace-causal-memory.md) | 2/3 → 3/3 |
| 136 | 4 | [paper-unified-fluid-robot-multiphysics-swimming](../../wiki/entities/paper-unified-fluid-robot-multiphysics-swimming.md) | 2/3 → 3/3 |
| 137 | 4 | [paper-vitar](../../wiki/entities/paper-vitar.md) | 1/3 → 3/3 |
| 138 | 4 | [paper-wa-specdec](../../wiki/entities/paper-wa-specdec.md) | 1/3 → 3/3 |
| 139 | 4 | [paper-weave](../../wiki/entities/paper-weave.md) | 2/3 → 3/3 |
| 140 | 4 | [paper-wiyh](../../wiki/entities/paper-wiyh.md) | 2/3 → 3/3 |
| 141 | 4 | [paper-x-cache](../../wiki/entities/paper-x-cache.md) | 2/3 → 3/3 |
| 142 | 4 | [paper-zeno-1-collaborative-intelligence](../../wiki/entities/paper-zeno-1-collaborative-intelligence.md) | 1/3 → 3/3 |
| 143 | 4 | [paper-zero-hlm](../../wiki/entities/paper-zero-hlm.md) | 1/3 → 3/3 |
| 144 | 4 | [pulse-physics](../../wiki/entities/pulse-physics.md) | 2/3 → 3/3 |
| 146 | 4 | [robotis-thormang3](../../wiki/entities/robotis-thormang3.md) | 2/3 → 3/3 |
| 147 | 4 | [starter-kit-racing](../../wiki/entities/starter-kit-racing.md) | 1/3 → 3/3 |
| 148 | 4 | [swtbkim-openfoam-claude-suite](../../wiki/entities/swtbkim-openfoam-claude-suite.md) | 2/3 → 3/3 |
| 149 | 4 | [vorobjewsen30-max-ansys-mcp-server](../../wiki/entities/vorobjewsen30-max-ansys-mcp-server.md) | 2/3 → 3/3 |
| 151 | 4 | [humanoid-eight-capabilities-technology-map](../../wiki/overview/humanoid-eight-capabilities-technology-map.md) | 1/3 → 3/3 |
| 152 | 4 | [robot-control-paradigm-adaptive-control](../../wiki/overview/robot-control-paradigm-adaptive-control.md) | 2/3 → 3/3 |
| 153 | 4 | [robot-control-paradigm-classical-linear-feedback](../../wiki/overview/robot-control-paradigm-classical-linear-feedback.md) | 2/3 → 3/3 |
| 154 | 4 | [robot-control-paradigm-model-based-nonlinear-dynamics](../../wiki/overview/robot-control-paradigm-model-based-nonlinear-dynamics.md) | 2/3 → 3/3 |
| 155 | 4 | [g1-video-dance-gvhmr-gmr-beyondmimic-multi-motion](../../wiki/queries/g1-video-dance-gvhmr-gmr-beyondmimic-multi-motion.md) | 2/3 → 3/3 |
| 156 | 4 | [humanoid-joint-motor-topology-selection](../../wiki/queries/humanoid-joint-motor-topology-selection.md) | 2/3 → 3/3 |
| 157 | 4 | [slam-second-spring-embodied](../../wiki/queries/slam-second-spring-embodied.md) | 2/3 → 3/3 |
| 158 | 3 | [rl-inverse-kinematics-five-approaches](../../wiki/comparisons/rl-inverse-kinematics-five-approaches.md) | 1/3 → 3/3 |
| 160 | 3 | [2836048681-cad-operations-skill](../../wiki/entities/2836048681-cad-operations-skill.md) | 2/3 → 3/3 |
| 161 | 3 | [asd-ste100-skill](../../wiki/entities/asd-ste100-skill.md) | 1/3 → 3/3 |
| 162 | 3 | [axis-composable-capability-library](../../wiki/entities/axis-composable-capability-library.md) | 2/3 → 3/3 |
| 164 | 3 | [cn-os-xmimic](../../wiki/entities/cn-os-xmimic.md) | 2/3 → 3/3 |
| 165 | 3 | [codersag-mechanical-mcp](../../wiki/entities/codersag-mechanical-mcp.md) | 2/3 → 3/3 |
| 166 | 3 | [craftnet](../../wiki/entities/craftnet.md) | 2/3 → 3/3 |
| 167 | 3 | [engineai-native-sdk](../../wiki/entities/engineai-native-sdk.md) | 2/3 → 3/3 |
| 168 | 3 | [engineai-rl-lab](../../wiki/entities/engineai-rl-lab.md) | 2/3 → 3/3 |
| 169 | 3 | [ezrajay2333-openfoam-simulation](../../wiki/entities/ezrajay2333-openfoam-simulation.md) | 2/3 → 3/3 |
| 170 | 3 | [fluiduse](../../wiki/entities/fluiduse.md) | 2/3 → 3/3 |
| 171 | 3 | [flux-3-action](../../wiki/entities/flux-3-action.md) | 1/3 → 3/3 |
| 172 | 3 | [geo-sleuth](../../wiki/entities/geo-sleuth.md) | 1/3 → 3/3 |
| 173 | 3 | [grove-g1](../../wiki/entities/grove-g1.md) | 2/3 → 3/3 |
| 174 | 3 | [immersive-web-emulation-runtime](../../wiki/entities/immersive-web-emulation-runtime.md) | 2/3 → 3/3 |
| 175 | 3 | [jackhan-walke3-controller](../../wiki/entities/jackhan-walke3-controller.md) | 1/3 → 3/3 |
| 176 | 3 | [laya-coreml](../../wiki/entities/laya-coreml.md) | 2/3 → 3/3 |
| 177 | 3 | [manda-robotics-open-policy-evaluation](../../wiki/entities/manda-robotics-open-policy-evaluation.md) | 2/3 → 3/3 |
| 178 | 3 | [microban-humanoid](../../wiki/entities/microban-humanoid.md) | 1/3 → 3/3 |
| 179 | 3 | [nordschleife-racer](../../wiki/entities/nordschleife-racer.md) | 1/3 → 3/3 |
| 180 | 3 | [paper-adm-ba](../../wiki/entities/paper-adm-ba.md) | 1/3 → 3/3 |
| 181 | 3 | [paper-airoa-0](../../wiki/entities/paper-airoa-0.md) | 1/3 → 3/3 |
| 182 | 3 | [paper-alloego-vlm](../../wiki/entities/paper-alloego-vlm.md) | 1/3 → 3/3 |
| 183 | 3 | [paper-argus-deepfake-forensics](../../wiki/entities/paper-argus-deepfake-forensics.md) | 2/3 → 3/3 |
| 184 | 3 | [paper-behaviorworldgen](../../wiki/entities/paper-behaviorworldgen.md) | 2/3 → 3/3 |
| 185 | 3 | [paper-better-curriculum](../../wiki/entities/paper-better-curriculum.md) | 1/3 → 3/3 |
| 186 | 3 | [paper-bifur-circuits](../../wiki/entities/paper-bifur-circuits.md) | 1/3 → 3/3 |
| 189 | 3 | [paper-catch-it-all](../../wiki/entities/paper-catch-it-all.md) | 1/3 → 3/3 |
| 190 | 3 | [paper-chunktrust](../../wiki/entities/paper-chunktrust.md) | 2/3 → 3/3 |
| 191 | 3 | [paper-compression-is-routing](../../wiki/entities/paper-compression-is-routing.md) | 2/3 → 3/3 |
| 192 | 3 | [paper-coref-gs](../../wiki/entities/paper-coref-gs.md) | 1/3 → 3/3 |
| 193 | 3 | [paper-correctvla](../../wiki/entities/paper-correctvla.md) | 1/3 → 3/3 |
| 194 | 3 | [paper-cross-view-action-consistency-vla](../../wiki/entities/paper-cross-view-action-consistency-vla.md) | 1/3 → 3/3 |
| 195 | 3 | [paper-dart-sam3-realtime](../../wiki/entities/paper-dart-sam3-realtime.md) | 2/3 → 3/3 |
| 196 | 3 | [paper-dash-opsd](../../wiki/entities/paper-dash-opsd.md) | 2/3 → 3/3 |
| 197 | 3 | [paper-davis-humanoid-soccer](../../wiki/entities/paper-davis-humanoid-soccer.md) | 1/3 → 3/3 |
| 198 | 3 | [paper-designing-physics-experiments-with-ai](../../wiki/entities/paper-designing-physics-experiments-with-ai.md) | 2/3 → 3/3 |
| 199 | 3 | [paper-diffusion-based-world-models-survey](../../wiki/entities/paper-diffusion-based-world-models-survey.md) | 2/3 → 3/3 |
| 200 | 3 | [paper-dna](../../wiki/entities/paper-dna.md) | 1/3 → 3/3 |
| 201 | 3 | [paper-drive-diversity-rl-vla](../../wiki/entities/paper-drive-diversity-rl-vla.md) | 1/3 → 3/3 |
| 202 | 3 | [paper-dual-cam-parallel-elastic-ankle](../../wiki/entities/paper-dual-cam-parallel-elastic-ankle.md) | 2/3 → 3/3 |
| 203 | 3 | [paper-dwmp](../../wiki/entities/paper-dwmp.md) | 1/3 → 3/3 |
| 204 | 3 | [paper-dynin-robotics](../../wiki/entities/paper-dynin-robotics.md) | 1/3 → 3/3 |
| 205 | 3 | [paper-effvla](../../wiki/entities/paper-effvla.md) | 2/3 → 3/3 |
| 206 | 3 | [paper-embodied-manipulation-foundation-models-survey](../../wiki/entities/paper-embodied-manipulation-foundation-models-survey.md) | 2/3 → 3/3 |
| 207 | 3 | [paper-embodiedlab](../../wiki/entities/paper-embodiedlab.md) | 1/3 → 3/3 |
| 208 | 3 | [paper-event2reward](../../wiki/entities/paper-event2reward.md) | 1/3 → 3/3 |
| 209 | 3 | [paper-evperiscope](../../wiki/entities/paper-evperiscope.md) | 1/3 → 3/3 |
| 210 | 3 | [paper-extracting-legged-locomotion-heuristics-rpc](../../wiki/entities/paper-extracting-legged-locomotion-heuristics-rpc.md) | 2/3 → 3/3 |
| 211 | 3 | [paper-facet-0](../../wiki/entities/paper-facet-0.md) | 2/3 → 3/3 |
| 212 | 3 | [paper-fast-vla-once-per-episode](../../wiki/entities/paper-fast-vla-once-per-episode.md) | 2/3 → 3/3 |
| 213 | 3 | [paper-fcts-failure-guided-curriculum](../../wiki/entities/paper-fcts-failure-guided-curriculum.md) | 1/3 → 3/3 |

## 尚未升满的原因

- 第 18 名 [nexus-humanoid](../../wiki/entities/paper-nexus-terrain-adaptive-teleoperation.md)：旧节点指向同一 2609.39000 及同一项目主页；独立 canonical 为 wiki/entities/paper-nexus-terrain-adaptive-teleoperation.md，保留、不重复抬分。
- 第 31 名 [paper-humanoidumi](../../wiki/entities/paper-humanoidumi.md)：arXiv:2606.27239 最新 v2 为作者已撤稿记录，未找到替代的同题正式原文；不将历史 v1 当有效发布。
- 第 58 名 [paper-zhu-howe-halbach-pm-machines-review](../../wiki/entities/paper-zhu-howe-halbach-pm-machines-review.md)：出版社 DOI 10.1049/ip-epa:20010479 和作者条目可定位综述；未获 2001 年同篇全文，White Rose 的 2002 离散分段和 2004 场分析是不同论文，不能替代。
- 第 62 名 [deep-rl-off-on-policy-evolution](../../wiki/overview/deep-rl-off-on-policy-evolution.md)：PinkRobot 原发 https://mp.weixin.qq.com/s/gfL23ksN1FeXNTp5kpUpsw 无法取得；站内归档明确「归纳，非全文」，PPO/SAC 分论文不能替代这篇特定演进文章。
- 第 64 名 [humanoid-motion-intelligence-day6-engineering-deployment](../../wiki/overview/humanoid-motion-intelligence-day6-engineering-deployment.md)：原发 https://mp.weixin.qq.com/s/Cb6Ykytada53ZLE4qbUb6g 不可访问；归档只有用户所供 27 页 PDF 的二次索引，当前没有 PDF 正文。
- 第 66 名 [mimic-control-evolution-lineage](../../wiki/overview/mimic-control-evolution-lineage.md)：PinkRobot 原发 https://mp.weixin.qq.com/s/SEBbND3AJiPU-8hrw2aiBw 无法取得；站内现有非全文摘编，DeepMimic 与 BeyondMimic 各自材料不替代该七代策展原稿。
- 第 69 名 [vla-evolution-lineage](../../wiki/overview/vla-evolution-lineage.md)：PinkRobot 原发 https://mp.weixin.qq.com/s/w2QP2RXmpA5juqUjyd0tsQ 无法取得；仓内归纳非全文，Figure 公告只覆盖一个旁证而非同篇作者稿。
- 第 145 名 [pylabrobot](../../wiki/entities/pylabrobot.md)：既有归档明确只通读 20 页 bioRxiv v1，未取得 Device 正式版；官网文档原文范围仍缺长页及多数手写页，因此不改 original 与 draft 健康度封顶。
- 第 150 名 [contact-net](../../wiki/methods/contact-net.md)：所引 Qin 2020《ContactNet: Weakly Supervised Learning of Grasping Surfaces》未找到可确认出版记录或作者原文；公开的 Bratta 等 ContactNet（UR 2024）是足式多接触规划，不是本节点的点云抓取。现有 perception.md 归档不等于该原文。
- 第 159 名 [electric-motor-fundamentals](../../wiki/concepts/electric-motor-fundamentals.md)：公众号原链接未取得正文，现存 raw 是单条 32 问占位描述，不足以对照原 FAQ 的内容或范围。
- 第 163 名 [cai-aa-freecad-automation-skill](../../wiki/entities/cai-aa-freecad-automation-skill.md)：旧时序只核对部分 FreeCAD 脚本，固定 ca12e96 的完整技能入口与对应装配和制图原文尚未复核；保留原分直到身份与版本相符。
- 第 187 名 [paper-bioimpedance-eim-wearable-myography](../../wiki/entities/paper-bioimpedance-eim-wearable-myography.md)：Science Robotics DOI 页面提供摘要、补充图和访问提示；作者 Zenodo 数据与图表笔记本不是正文，未取得开放一手全文。
- 第 188 名 [paper-bledt-rpc-thesis](../../wiki/entities/paper-bledt-rpc-thesis.md)：MIT DSpace 目录和完整论文文件名可见，但当前下载未取到可解析 PDF；不以摘要或另篇 RPC 论文替代博士论文。

原文与公开源码核对不等同于训练、仿真或实机跑通；仓库健康评分规则未变。
