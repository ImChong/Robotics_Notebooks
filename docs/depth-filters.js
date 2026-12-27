/*
 * 路线视图（Depth Filters）单一事实源。
 * 包含主路线 roadmap/motion-control.md + 策展的 38 条 roadmap/depth-*.md 纵深路线；
 * 由 graph.html（路线筛选）、detail.html（「所属路线」）与 roadmap.html（「路线视图」徽标）共享。
 *
 * 命中优先级（与 graph.html nodeMatchesDepth 一致）：
 *   excludeSegments 命中 → 直接排除；ids 显式纳入 → 命中；
 *   communities 命中（主或次社区，id 为 schema/topics.json 的 community-<topic-id>）→ 命中；
 *   segments 命中任一 → 命中。
 *
 * segments 匹配规则：
 *   - 无分隔符的单 token：与 node id 按 [/._-] 切开后的词元集合做精确命中；
 *   - 含 - / _ 的多 token：在把 id 分隔符归一为 '-' 后的路径串上做子串命中
 *     （因此 loco-manip 可命中 .../loco-manipulation...，sim-to-real 可命中
 *     ...closing_sim_to_real_gap...）。勿把过短词干放进多 token segments。
 *
 * 每条路线的汇总锚点是对应 roadmap/*.md（DEPTH_META.wikiPath），
 * 并写入 DEPTH_FILTERS[key].ids 以保证路线视图下始终可见。
 */
(function (global) {
  'use strict';

  /* 主路线置顶，其后与首页 / roadmap/README 一致的纵深历史顺序（38 条）。 */
  var DEPTH_ORDER = [
    'motion-control',
    'pcb-design',
    'teleoperation',
    'state-estimation',
    'motion-planning',
    'rocket-landing',
    'torque-motor-design',
    'classical-control',
    'humanoid-hardware-design',
    'robot-modeling-digital-twin',
    'realtime-systems',
    'safe-control',
    'rsi',
    'contact-manipulation',
    'navigation',
    'model-architecture',
    'multi-robot-collaboration',
    'imitation-learning',
    'rl-locomotion',
    'loco-manipulation',
    'humanoid-soccer',
    'motion-retargeting',
    'car-racing',
    'humanoid-swarm-performance',
    'drone-racing',
    'cross-embodiment',
    'sim2real',
    'humanoid-boxing',
    'icl',
    'bfm',
    'embodied-eval',
    'perceptive-locomotion',
    'agentic-robotics',
    'motion-generation',
    'robotics-diffusion-dit-flow',
    'vla',
    'real2sim',
    'embodied-data',
    'wam'
  ];

  var DEPTH_HUB_IDS = {
    'motion-control': 'roadmap/motion-control.md',
    'pcb-design': 'roadmap/depth-pcb-design.md',
    'teleoperation': 'roadmap/depth-teleoperation.md',
    'state-estimation': 'roadmap/depth-state-estimation.md',
    'motion-planning': 'roadmap/depth-motion-planning.md',
    'rocket-landing': 'roadmap/depth-rocket-landing.md',
    'torque-motor-design': 'roadmap/depth-torque-motor-design.md',
    'classical-control': 'roadmap/depth-classical-control.md',
    'humanoid-hardware-design': 'roadmap/depth-humanoid-hardware-design.md',
    'robot-modeling-digital-twin': 'roadmap/depth-robot-modeling-digital-twin.md',
    'realtime-systems': 'roadmap/depth-realtime-systems.md',
    'safe-control': 'roadmap/depth-safe-control.md',
    'rsi': 'roadmap/depth-rsi.md',
    'contact-manipulation': 'roadmap/depth-contact-manipulation.md',
    'navigation': 'roadmap/depth-navigation.md',
    'model-architecture': 'roadmap/depth-model-architecture.md',
    'multi-robot-collaboration': 'roadmap/depth-multi-robot-collaboration.md',
    'imitation-learning': 'roadmap/depth-imitation-learning.md',
    'rl-locomotion': 'roadmap/depth-rl-locomotion.md',
    'loco-manipulation': 'roadmap/depth-loco-manipulation.md',
    'humanoid-soccer': 'roadmap/depth-humanoid-soccer.md',
    'motion-retargeting': 'roadmap/depth-motion-retargeting.md',
    'car-racing': 'roadmap/depth-car-racing.md',
    'humanoid-swarm-performance': 'roadmap/depth-humanoid-swarm-performance.md',
    'drone-racing': 'roadmap/depth-drone-racing.md',
    'cross-embodiment': 'roadmap/depth-cross-embodiment.md',
    'sim2real': 'roadmap/depth-sim2real.md',
    'humanoid-boxing': 'roadmap/depth-humanoid-boxing.md',
    'icl': 'roadmap/depth-icl.md',
    'bfm': 'roadmap/depth-bfm.md',
    'embodied-eval': 'roadmap/depth-embodied-eval.md',
    'perceptive-locomotion': 'roadmap/depth-perceptive-locomotion.md',
    'agentic-robotics': 'roadmap/depth-agentic-robotics.md',
    'motion-generation': 'roadmap/depth-motion-generation.md',
    'robotics-diffusion-dit-flow': 'roadmap/depth-robotics-diffusion-dit-flow.md',
    'vla': 'roadmap/depth-vla.md',
    'real2sim': 'roadmap/depth-real2sim.md',
    'embodied-data': 'roadmap/depth-embodied-data.md',
    'wam': 'roadmap/depth-wam.md'
  };

  function hubIdSet(key) {
    var hub = DEPTH_HUB_IDS[key];
    return hub ? new Set([hub]) : null;
  }

  function mergeIds(key, extra) {
    var base = hubIdSet(key);
    if (!extra) return base;
    if (!base) return extra;
    var merged = new Set(base);
    extra.forEach(function (id) { merged.add(id); });
    return merged;
  }

  var DEPTH_FILTERS = {
    /* 主路线：以 motion-control.md 正文链出的 wiki 节点为命中集（不含 depth-* 纵深页）。 */
    'motion-control': {
      segments: new Set(),
      ids: mergeIds('motion-control', [
        'wiki/comparisons/can-vs-ethercat-joint-bus.md',
        'wiki/comparisons/gmr-vs-nmr-vs-reactor.md',
        'wiki/comparisons/humanoid-reference-motion-datasets.md',
        'wiki/comparisons/mpc-vs-rl.md',
        'wiki/comparisons/onnxruntime-vs-mnn-vs-tensorrt.md',
        'wiki/comparisons/ppo-vs-sac.md',
        'wiki/comparisons/robot-policy-deployment-dev-board-selection.md',
        'wiki/comparisons/so3-rotation-representations.md',
        'wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md',
        'wiki/comparisons/wbc-vs-rl.md',
        'wiki/concepts/can-bus-protocol.md',
        'wiki/concepts/capture-point-dcm.md',
        'wiki/concepts/cartpole.md',
        'wiki/concepts/centroidal-dynamics.md',
        'wiki/concepts/contact-dynamics.md',
        'wiki/concepts/contact-estimation.md',
        'wiki/concepts/control-inference-frequency-decoupling.md',
        'wiki/concepts/deep-learning-foundations.md',
        'wiki/concepts/diffusion-transformer.md',
        'wiki/concepts/digital-control-sampling-period.md',
        'wiki/concepts/domain-randomization.md',
        'wiki/concepts/embodied-rl-minimal-closed-loop.md',
        'wiki/concepts/ethercat-protocol.md',
        'wiki/concepts/floating-base-dynamics.md',
        'wiki/concepts/flow-matching-embodied-policy.md',
        'wiki/concepts/foundation-policy.md',
        'wiki/concepts/friction-compensation.md',
        'wiki/concepts/functional-taxonomy-world-models.md',
        'wiki/concepts/gravity-compensation.md',
        'wiki/concepts/hand-eye-calibration.md',
        'wiki/concepts/hqp.md',
        'wiki/concepts/humanoid-policy-observation-inputs.md',
        'wiki/concepts/impedance-control.md',
        'wiki/concepts/implicit-explicit-actuator-modeling.md',
        'wiki/concepts/joint-friction-models.md',
        'wiki/concepts/kinematic-vs-dynamic-feasibility.md',
        'wiki/concepts/lip-zmp.md',
        'wiki/concepts/motion-data-quality.md',
        'wiki/concepts/motion-retargeting-pipeline.md',
        'wiki/concepts/motion-retargeting.md',
        'wiki/concepts/multi-head-attention.md',
        'wiki/concepts/null-space-control.md',
        'wiki/concepts/optimal-control.md',
        'wiki/concepts/receding-horizon-policy-execution.md',
        'wiki/concepts/rgbd-camera-model.md',
        'wiki/concepts/ros2-basics.md',
        'wiki/concepts/sim2real.md',
        'wiki/concepts/state-estimation.md',
        'wiki/concepts/system-identification.md',
        'wiki/concepts/transformer.md',
        'wiki/concepts/tsid.md',
        'wiki/concepts/vision-transformer.md',
        'wiki/concepts/whole-body-control.md',
        'wiki/concepts/world-action-models.md',
        'wiki/entities/amass.md',
        'wiki/entities/cmu-optimal-control-curriculum.md',
        'wiki/entities/cosmos-transfer.md',
        'wiki/entities/course-datawhale-dive-into-embodied-ai.md',
        'wiki/entities/course-shipitko-modern-robotics-physical-ai.md',
        'wiki/entities/crocoddyl.md',
        'wiki/entities/dreamwaq-plus.md',
        'wiki/entities/extreme-parkour.md',
        'wiki/entities/gr00t-wholebodycontrol.md',
        'wiki/entities/hands-on-rl-book.md',
        'wiki/entities/humanoid-robot.md',
        'wiki/entities/isaac-gr00t.md',
        'wiki/entities/isaac-gym-isaac-lab.md',
        'wiki/entities/isaac-lab.md',
        'wiki/entities/isaac-sim.md',
        'wiki/entities/lafan1-dataset.md',
        'wiki/entities/learn-robotics-qqfly-guide.md',
        'wiki/entities/legged-gym.md',
        'wiki/entities/linear-algebra-curriculum.md',
        'wiki/entities/mimickit.md',
        'wiki/entities/mit-mini-cheetah.md',
        'wiki/entities/modern-robotics-book.md',
        'wiki/entities/numerical-optimization-curriculum.md',
        'wiki/entities/nvidia-cosmos.md',
        'wiki/entities/nvidia-jetson.md',
        'wiki/entities/nvidia-physical-ai-datasets.md',
        'wiki/entities/nvidia-sonic.md',
        'wiki/entities/onnx.md',
        'wiki/entities/onnxruntime.md',
        'wiki/entities/paper-act.md',
        'wiki/entities/paper-attention-is-all-you-need.md',
        'wiki/entities/paper-dit-scalable-diffusion-transformers.md',
        'wiki/entities/paper-gr00t-n1-5.md',
        'wiki/entities/paper-hrl-stack-34-gr00t-n1.md',
        'wiki/entities/paper-pi0.md',
        'wiki/entities/paper-pi05-open-world-vla.md',
        'wiki/entities/paper-rcl-2407-07726-paligemma-a-versatile-3b-vlm-for-transfer.md',
        'wiki/entities/paper-real-time-chunking.md',
        'wiki/entities/paper-reco.md',
        'wiki/entities/paper-ros-quigley-2009.md',
        'wiki/entities/paper-ros2-macenski-2022.md',
        'wiki/entities/paper-ross-dagger.md',
        'wiki/entities/paper-sa-2501-03575-cosmos-world-foundation-model-platform-for-physi.md',
        'wiki/entities/paper-wampler-damped-least-squares-ik.md',
        'wiki/entities/perfetto.md',
        'wiki/entities/pinocchio.md',
        'wiki/entities/pybullet.md',
        'wiki/entities/rl-mpc-locomotion.md',
        'wiki/entities/ros2-control.md',
        'wiki/entities/tensorrt.md',
        'wiki/formalizations/contact-wrench-cone.md',
        'wiki/formalizations/control-loop-latency-modeling.md',
        'wiki/formalizations/cross-modal-attention.md',
        'wiki/formalizations/forward-kinematics.md',
        'wiki/formalizations/inverse-kinematics.md',
        'wiki/formalizations/lqr.md',
        'wiki/formalizations/mdp.md',
        'wiki/formalizations/motion-retargeting-objective.md',
        'wiki/formalizations/pomdp.md',
        'wiki/formalizations/robot-jacobian.md',
        'wiki/formalizations/se3-representation.md',
        'wiki/formalizations/tsid-formulation.md',
        'wiki/formalizations/vla-tokenization.md',
        'wiki/formalizations/zmp-lip.md',
        'wiki/methods/action-chunking.md',
        'wiki/methods/actuator-network.md',
        'wiki/methods/amp-reward.md',
        'wiki/methods/behavior-cloning.md',
        'wiki/methods/beyondmimic.md',
        'wiki/methods/computed-torque-control.md',
        'wiki/methods/dagger.md',
        'wiki/methods/deepmimic.md',
        'wiki/methods/diffusion-policy.md',
        'wiki/methods/gae.md',
        'wiki/methods/generative-world-models.md',
        'wiki/methods/her.md',
        'wiki/methods/imitation-learning.md',
        'wiki/methods/model-predictive-control.md',
        'wiki/methods/motion-retargeting-gmr.md',
        'wiki/methods/pi07-policy.md',
        'wiki/methods/pid-control.md',
        'wiki/methods/policy-optimization.md',
        'wiki/methods/ppo.md',
        'wiki/methods/reinforcement-learning.md',
        'wiki/methods/robot-model-description-workflow.md',
        'wiki/methods/teacher-student-dagger-training.md',
        'wiki/methods/trajectory-optimization.md',
        'wiki/methods/vla.md',
        'wiki/overview/bfm-category-03-intrinsic-reward-pretraining.md',
        'wiki/overview/humanoid-amp-motion-prior-survey.md',
        'wiki/overview/humanoid-motion-control-know-how.md',
        'wiki/overview/mit-flow-matching-diffusion-2026.md',
        'wiki/overview/motor-drive-firmware-bus-protocols.md',
        'wiki/overview/navigation-slam-autonomy-stack.md',
        'wiki/overview/shenlan-embodied-ai-fundamentals-series.md',
        'wiki/queries/legged-humanoid-rl-pd-gain-setting.md',
        'wiki/queries/mpc-solver-selection.md',
        'wiki/queries/mpc-tuning-guide.md',
        'wiki/queries/open-source-motion-control-projects.md',
        'wiki/queries/real-time-control-middleware-guide.md',
        'wiki/queries/rl-sim2real-deployment-conditions.md',
        'wiki/queries/robot-policy-debug-playbook.md',
        'wiki/queries/sim2real-checklist.md',
        'wiki/queries/vla-deployment-guide.md',
        'wiki/queries/wbc-implementation-guide.md',
        'wiki/queries/wbc-tuning-guide.md',
        'wiki/tasks/locomotion.md',
        'wiki/tasks/manipulation.md'
      ])
    },
    'pcb-design': {
      segments: new Set([
        'pcb', 'eda', 'kicad', 'altium', 'atopile', 'tscircuit', 'qucs',
        'heypcb', 'konnect', 'part-db', 'electromagnetic-isolation'
      ]),
      ids: mergeIds('pcb-design', [
        'wiki/concepts/uart-serial-communication.md',
        'wiki/concepts/ttl-serial-logic-level.md',
        'wiki/concepts/rs-485-serial-bus.md',
        'wiki/concepts/rs-232-serial-interface.md',
        'wiki/concepts/can-fd.md',
        'wiki/concepts/robot-power-distribution-architecture.md',
        'wiki/concepts/joint-encoder-selection.md',
        'wiki/overview/humanoid-hardware-101-power-compute-electronics.md',
        'wiki/overview/hub-actuator-drive-chain.md',
        'wiki/entities/moteus.md',
        'wiki/entities/vesc.md',
        'wiki/entities/simplefoc.md',
        'wiki/entities/tinymovr.md',
        'wiki/entities/wokwi.md',
        'wiki/entities/tinkercad.md',
        'wiki/entities/serial-studio.md',
        'wiki/entities/ukmarsbot.md',
        'wiki/entities/wolfiemouse.md',
        'wiki/entities/opentac.md'
      ])
    },
    'teleoperation': {
      segments: new Set([
        'teleoperation', 'teleop', 'teleoperate', 'exoskeleton', 'mocap',
        'visionpro', 'open-television', 'homie', 'textop', 'dexumi', 'osmo',
        'data-gloves', 'vision-teleop'
      ]),
      ids: mergeIds('teleoperation', [
        'wiki/tasks/teleoperation.md',
        'wiki/comparisons/data-gloves-vs-vision-teleop.md'
      ])
    },
    'state-estimation': {
      segments: new Set(['state-estimation', 'contact-estimation', 'kalman-filter', 'inertial-odometry', 'sensor-fusion']),
      ids: mergeIds('state-estimation', [
        'wiki/concepts/contact-estimation.md',
        'wiki/concepts/humanoid-policy-observation-inputs.md',
        'wiki/concepts/imu-principles-algorithms-camera-sync.md',
        'wiki/concepts/state-estimation.md',
        'wiki/entities/paper-kinetics-observer-2406-13267.md',
        'wiki/entities/paper-sg-odom-2611-20710.md',
        'wiki/formalizations/ekf.md',
        'wiki/formalizations/robot-jacobian.md',
        'wiki/formalizations/unit-quaternion-so3.md',
        'wiki/overview/hub-state-estimation.md'
      ])
    },
    'motion-planning': {
      segments: new Set(['motion-planning', 'trajectory-optimization', 'footstep-planning', 'rrt', 'collision-detection']),
      ids: mergeIds('motion-planning', [
        'wiki/concepts/collision-distance-optimization.md',
        'wiki/concepts/footstep-planning.md',
        'wiki/concepts/force-control-basics.md',
        'wiki/concepts/kinematic-vs-dynamic-feasibility.md',
        'wiki/entities/modern-robotics-book.md',
        'wiki/entities/moveit2.md',
        'wiki/entities/ompl.md',
        'wiki/entities/ruckig.md',
        'wiki/methods/a-star.md',
        'wiki/methods/rrt.md',
        'wiki/methods/rrt-connect.md',
        'wiki/methods/time-optimal-path-parameterization.md',
        'wiki/methods/trajectory-optimization.md'
      ])
    },
    'rocket-landing': {
      segments: new Set([
        'rocket', 'convexification', 'powered-descent'
      ]),
      ids: mergeIds('rocket-landing', [
        'wiki/concepts/powered-descent-guidance.md',
        'wiki/methods/lossless-convexification.md',
        'wiki/methods/successive-convexification.md',
        'wiki/methods/convex-relaxation-robotics.md'
      ])
    },
    'torque-motor-design': {
      segments: new Set([
        'torque', 'motor', 'actuator', 'foc', 'qdd', 'electromagnetic',
        'winding', 'dynamometer', 'simplefoc', 'pyleecan', 'femm',
        'field-oriented', 'armature', 'friction-compensation', 'roller-screw'
      ]),
      ids: mergeIds('torque-motor-design', [
        'wiki/overview/hub-actuator-drive-chain.md',
        'wiki/queries/actuator-drive-chain-selection-loop.md',
        'wiki/entities/simplefoc.md',
        'wiki/entities/kicad.md',
        'wiki/entities/altium-designer.md',
        'wiki/concepts/field-oriented-control.md',
        'wiki/concepts/armature-modeling.md',
        'wiki/methods/sim2real-joint-sysid-experiment-design.md',
        'wiki/concepts/friction-compensation.md',
        'wiki/concepts/planetary-roller-screw-humanoid-leg-actuation.md'
      ])
    },
    'classical-control': {
      segments: new Set([
        'wbc', 'tsid', 'hqp', 'mpc', 'zmp', 'lip', 'centroidal', 'whole',
        'body', 'balance', 'hierarchical', 'model-predictive',
        'capture-point', 'floating-base', 'optimal-control', 'crocoddyl'
      ]),
      ids: mergeIds('classical-control', [
        'wiki/overview/hub-wbc.md',
        'wiki/concepts/whole-body-control.md',
        'wiki/methods/model-predictive-control.md',
        'wiki/concepts/capture-point-dcm.md',
        'wiki/concepts/floating-base-dynamics.md',
        'wiki/concepts/optimal-control.md',
        'wiki/entities/crocoddyl.md'
      ])
    },
    'humanoid-hardware-design': {
      segments: new Set([
        'hardware', 'mechanical', 'chassis', 'ethercat', 'can', 'uart',
        'dds', 'rs485', 'communication', 'protocol', 'bus', 'firmware',
        'power', 'electronics', 'kicad', 'altium'
      ]),
      ids: mergeIds('humanoid-hardware-design', [
        'wiki/overview/hub-communication.md',
        'wiki/overview/hub-systems-engineering.md',
        'wiki/overview/hub-actuator-drive-chain.md'
      ])
    },
    'robot-modeling-digital-twin': {
      segments: new Set([
        'urdf', 'mjcf', 'sdformat', 'openusd', 'usd', 'simready',
        'digital-twin', 'step2urdf', 'urdf-studio', 'text-to-cad', 'cad',
        'cadquery', 'gencad', 'freecad', 'openscad', 'armature',
        'software-in-the-loop', 'hardware-in-the-loop', 'processor-in-the-loop',
        'parametric-cad', 'robot-model-description', 'robot-simulation-integration',
        'robot-sensor-integration'
      ]),
      ids: mergeIds('robot-modeling-digital-twin', [
        'wiki/concepts/digital-twin.md',
        'wiki/comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md',
        'wiki/concepts/urdf-robot-description.md',
        'wiki/concepts/sdf.md',
        'wiki/concepts/robot-simulation-three-layers.md',
        'wiki/concepts/robot-dynamics-simulation-vs-calibration.md',
        'wiki/concepts/robot-link-and-rotor-inertia.md',
        'wiki/concepts/armature-modeling.md',
        'wiki/concepts/humanoid-parallel-joint-kinematics.md',
        'wiki/concepts/implicit-explicit-actuator-modeling.md',
        'wiki/concepts/joint-friction-models.md',
        'wiki/concepts/contact-dynamics.md',
        'wiki/concepts/differentiable-simulation.md',
        'wiki/concepts/software-in-the-loop.md',
        'wiki/concepts/hardware-in-the-loop.md',
        'wiki/concepts/processor-in-the-loop-sim2real.md',
        'wiki/concepts/system-identification.md',
        'wiki/concepts/humanoid-closed-loop-inertia-calibration.md',
        'wiki/concepts/simulation-evaluation-infrastructure.md',
        'wiki/concepts/physics-fidelity-sim2real-gap.md',
        'wiki/comparisons/adams-vs-mujoco-vs-isaac-sim-three-problem-types.md',
        'wiki/comparisons/3d-as-code-to-robot-simulation.md',
        'wiki/comparisons/robot-description-catalogs.md',
        'wiki/queries/simulation-physics-fidelity.md',
        'wiki/queries/simulator-selection-guide.md',
        'wiki/queries/wheeled-dual-arm-humanoid-urdf-workflow.md',
        'wiki/queries/urdf-link-inertia-real-robot-check.md',
        'wiki/methods/parametric-cad-workflow.md',
        'wiki/methods/robot-model-description-workflow.md',
        'wiki/methods/robot-simulation-integration.md',
        'wiki/methods/robot-sensor-integration.md',
        'wiki/methods/robot-simulation-scene-generation.md',
        'wiki/entities/adams.md',
        'wiki/entities/freecad.md',
        'wiki/entities/nvidia-usd-brep-smlib.md',
        'wiki/entities/nvidia-learn-openusd.md',
        'wiki/entities/nvidia-omniverse.md',
        'wiki/entities/nvidia-simready-central.md',
        'wiki/entities/lightwheel-simready.md',
        'wiki/entities/omnigraph.md',
        'wiki/entities/isaac-sim.md',
        'wiki/entities/mujoco.md',
        'wiki/entities/mujoco-sysid.md',
        'wiki/entities/gazebo-sim.md',
        'wiki/entities/newton-physics.md',
        'wiki/entities/genesis-sim.md',
        'wiki/entities/drake.md',
        'wiki/entities/pinocchio.md',
        'wiki/entities/prime-system-id.md',
        'wiki/entities/paper-certified-sysid-humanoid.md',
        'wiki/entities/g1-pushrod-ankle-closed-loop-modeling.md',
        'wiki/entities/step2urdf.md',
        'wiki/entities/urdf-studio.md',
        'wiki/entities/stackforce.md',
        'wiki/entities/robot-viewer.md',
        'wiki/entities/mjswan.md',
        'wiki/entities/paper-urdd-universal-robot-description-directory.md'
      ])
    },
    'realtime-systems': {
      segments: new Set(['rtos', 'real-time-control', 'realtime-scheduling', 'ethercat', 'ros2', 'inference-deployment-profiling']),
      ids: mergeIds('realtime-systems', [
        'wiki/concepts/can-bus-protocol.md',
        'wiki/concepts/clock-synchronization-algorithms.md',
        'wiki/concepts/control-inference-frequency-decoupling.md',
        'wiki/concepts/hardware-in-the-loop.md',
        'wiki/concepts/processor-in-the-loop-sim2real.md',
        'wiki/concepts/robot-safety-state-machine.md',
        'wiki/concepts/rtos-realtime-scheduling.md',
        'wiki/concepts/ros2-basics.md',
        'wiki/concepts/software-in-the-loop.md',
        'wiki/entities/embodiedrt.md',
        'wiki/entities/onnx.md',
        'wiki/entities/paper-asynchronous-robot-policies.md',
        'wiki/entities/paper-embodiedperf.md',
        'wiki/entities/paper-ros2smolvla.md',
        'wiki/entities/paper-swiftrtc.md',
        'wiki/queries/real-time-control-middleware-guide.md',
        'wiki/queries/robot-inference-deployment-profiling.md',
        'wiki/queries/sim2real-checklist.md'
      ])
    },
    'safe-control': {
      segments: new Set([
        'cbf', 'clf', 'safe', 'safety', 'barrier', 'lyapunov', 'cmdp',
        'recovery', 'shield'
      ]),
      ids: mergeIds('safe-control', [
        'wiki/overview/hub-safe-fine-tuning.md',
        'wiki/concepts/control-barrier-function.md',
        'wiki/queries/sim2real-closed-loop-engineering.md',
        'wiki/queries/sim2real-checklist.md',
        'wiki/entities/wbc-fsm.md',
        'wiki/entities/paper-fail-passive-gap.md',
        'wiki/entities/paper-ressafe.md',
        'wiki/entities/paper-motion-cerebellum-safewbc.md',
        'wiki/entities/paper-hrl-stack-41-safefall.md'
      ])
    },
    'rsi': {
      segments: new Set([
        'rsi', 'autoresearch', 'auto-research', 'self-improvement'
      ]),
      ids: mergeIds('rsi', [
        'wiki/concepts/recursive-self-improvement.md',
        'wiki/concepts/ai-auto-research.md',
        'wiki/queries/rsi-four-tier-five-pushes.md',
        'wiki/queries/real-robot-policy-autoresearch-harness.md',
        'wiki/methods/aspire.md',
        'wiki/methods/enpire.md',
        'wiki/methods/lwd.md',
        'wiki/entities/awesome-rsi.md',
        'wiki/entities/karpathy-autoresearch.md',
        'wiki/entities/paper-metarsi-v1.md',
        'wiki/entities/paper-rsi-survey-2607-07663.md',
        'wiki/entities/paper-harnessbank.md',
        'wiki/entities/paper-motus2.md',
        'wiki/entities/paper-from-agi-to-asi.md',
        'wiki/entities/sol-pi.md'
      ])
    },
    'contact-manipulation': {
      segments: new Set([
        'grasp', 'graspnet', 'anygrasp', 'dexterous', 'manipulation',
        'tactile', 'haptic', 'impedance', 'admittance', 'wrench',
        'force', 'compliance', 'contact', 'pick', 'place', 'bimanual',
        'contactmimic', 'dexverse', 'visuo-tactile'
      ]),
      excludeSegments: new Set(['reinforcement']),
      ids: mergeIds('contact-manipulation', [
        'wiki/overview/hub-grasp.md',
        'wiki/overview/hub-tactile.md',
        'wiki/overview/hub-contact-force-control.md',
        'wiki/queries/contact-wrench-closed-loop.md',
        'wiki/concepts/form-closure.md',
        'wiki/entities/paper-contactmimic.md',
        'wiki/entities/paper-dexverse.md',
        'wiki/concepts/visuo-tactile-fusion.md',
        'wiki/concepts/impedance-control.md',
        'wiki/tasks/manipulation.md'
      ])
    },
    'navigation': {
      segments: new Set([
        'navigation', 'slam', 'vio', 'lio', 'nav2', 'navigation2', 'vln',
        'localize', 'odometry', 'mapping', 'path', 'planning', 'cartographer',
        'orb-slam', 'habitat', 'matterport'
      ]),
      ids: mergeIds('navigation', [
        'wiki/overview/hub-state-estimation.md',
        'wiki/concepts/state-estimation.md',
        'wiki/entities/navigation2.md',
        'wiki/entities/cartographer.md',
        'wiki/entities/orb-slam3.md',
        'wiki/entities/habitat-sim.md',
        'wiki/entities/matterport3d-simulator.md'
      ])
    },
    'model-architecture': {
      segments: new Set([
        'architecture', 'transformer', 'attention', 'mamba', 'ssm', 'vit',
        'cnn', 'backbones', 'vision-backbone', 'network-architecture',
        'state-space-model'
      ]),
      ids: mergeIds('model-architecture', [
        'wiki/concepts/humanoid-policy-network-architecture.md',
        'wiki/concepts/humanoid-policy-observation-inputs.md',
        'wiki/concepts/deep-learning-foundations.md',
        'wiki/concepts/backpropagation.md',
        'wiki/concepts/convolutional-neural-network.md',
        'wiki/concepts/visual-representation-for-policy.md',
        'wiki/concepts/embodied-fm-latency-generalization-tradeoff.md',
        'wiki/concepts/control-inference-frequency-decoupling.md',
        'wiki/concepts/receding-horizon-policy-execution.md',
        'wiki/concepts/diffusion-model.md',
        'wiki/concepts/lora.md',
        'wiki/comparisons/rnn-cnn-transformer-mamba.md',
        'wiki/comparisons/deep-learning-optimizers.md',
        'wiki/comparisons/onnxruntime-vs-mnn-vs-tensorrt.md',
        'wiki/methods/action-chunking.md',
        'wiki/methods/unified-multimodal-tokens.md',
        'wiki/methods/unet.md',
        'wiki/entities/paper-octo.md',
        'wiki/methods/star-vla.md',
        'wiki/overview/hub-vision-backbone.md'
      ])
    },
    'multi-robot-collaboration': {
      segments: new Set([
        'multi-robot', 'multi-agent', 'multi-humanoid', 'dual-humanoid',
        'marl', 'ctde', 'collaborative', 'cooperation', 'swarm', 'fleet',
        'decentralized-multi', 'calm-decentralized', 'crazyswarm', 'ego-planner',
        'robocompiler', 'heave-ho', 'chorus', 'sai-sequential'
      ]),
      ids: mergeIds('multi-robot-collaboration', [
        'wiki/concepts/multi-robot-collaboration.md',
        'wiki/concepts/humanoid-multi-robot-coordination.md',
        'wiki/comparisons/multi-robot-coordination-architectures.md',
        'wiki/entities/paper-typed-plans-fleet-control.md',
        'wiki/concepts/collaborative-object-transport.md',
        'wiki/tasks/bimanual-manipulation.md',
        'wiki/tasks/loco-manipulation.md',
        'wiki/concepts/impedance-control.md',
        'wiki/concepts/force-control-basics.md',
        'wiki/concepts/hybrid-force-position-control.md',
        'wiki/concepts/contact-dynamics.md',
        'wiki/concepts/centroidal-dynamics.md',
        'wiki/concepts/floating-base-dynamics.md',
        'wiki/concepts/whole-body-control.md',
        'wiki/concepts/whole-body-coordination.md',
        'wiki/entities/paper-decentralized-multi-humanoid-pickup.md',
        'wiki/entities/paper-heave-ho-2611-22275.md',
        'wiki/entities/paper-rhythm-dual-humanoid-interaction.md',
        'wiki/entities/paper-amp-survey-17-teamhoi.md',
        'wiki/entities/paper-sai-sequential-asymmetric-imitation.md',
        'wiki/entities/paper-chorus.md',
        'wiki/entities/paper-mawam-coordinated-manipulation.md',
        'wiki/entities/paper-pingpongduo.md',
        'wiki/entities/paper-pave.md',
        'wiki/entities/paper-tangrambench-goma.md',
        'wiki/entities/paper-agentic-2609-23997.md',
        'wiki/entities/paper-agentic-2607-06990.md',
        'wiki/entities/paper-calm-decentralized-aerial-manipulation.md',
        'wiki/entities/paper-robocompiler-humanoids-composable-dynamics.md',
        'wiki/methods/marl.md',
        'wiki/comparisons/ctde-vs-decentralized-marl.md',
        'wiki/entities/paper-h2marl-hierarchical-heterogeneous-marl-humanoid.md',
        'wiki/entities/paper-end-of-reward-engineering.md',
        'wiki/entities/quad-swarm-rl.md',
        'wiki/entities/paper-gamma-world-multi-agent.md',
        'wiki/entities/paper-acap.md',
        'wiki/entities/paper-be-my-eye-comind.md',
        'wiki/entities/paper-creg-evidence-grounded-shared-belief.md',
        'wiki/entities/paper-agentic-2609-27720.md',
        'wiki/entities/paper-humanoid-soccer-swarm-intelligence.md',
        'wiki/entities/paper-notebook-a-hierarchical-model-based-system-for-high-perfo.md',
        'wiki/entities/paper-agentic-2609-08402.md',
        'wiki/concepts/ros2-basics.md',
        'wiki/concepts/dds-communication.md',
        'wiki/comparisons/ros2-vs-lcm.md',
        'wiki/concepts/clock-synchronization-algorithms.md',
        'wiki/entities/paper-nsdl-multirobot-2611-16671.md',
        'wiki/entities/paper-agentic-2602-21670.md',
        'wiki/entities/paper-agentic-2603-02669.md',
        'wiki/entities/paper-htrip-distance-index.md',
        'wiki/entities/paper-pa-sar.md',
        'wiki/entities/paper-srl-mpc.md',
        'wiki/entities/paper-social-force-mpc-cbf-group.md',
        'wiki/entities/paper-formation-control-tutorial.md',
        'wiki/entities/paper-swarm-micro-flying-robots-in-the-wild.md',
        'wiki/entities/ego-planner-swarm.md',
        'wiki/concepts/control-barrier-function.md',
        'wiki/concepts/safety-filter.md',
        'wiki/concepts/robot-safety-state-machine.md',
        'wiki/entities/paper-agentic-2607-23532.md',
        'wiki/entities/paper-agentic-2608-00337.md',
        'wiki/entities/paper-agentic-2609-12075.md',
        'wiki/methods/lwd.md',
        'wiki/entities/paper-lwd-fleet-scale-rl.md',
        'wiki/entities/crazyswarm2.md',
        'wiki/entities/paper-agentic-2609-28247.md',
        'wiki/entities/paper-agentic-2609-18520.md'
      ])
    },
    'imitation-learning': {
      segments: new Set([
        'imitation', 'behavior', 'cloning', 'dagger', 'demonstration',
        'il', 'bc', 'act', 'diffusion-policy', 'cross-embodiment',
        'action-chunking', 'behavior-cloning'
      ]),
      ids: mergeIds('imitation-learning', [
        'wiki/overview/hub-learning.md',
        'wiki/overview/hub-cross-embodiment.md',
        'wiki/overview/hub-data-pipeline.md',
        'wiki/methods/imitation-learning.md',
        'wiki/methods/behavior-cloning.md',
        'wiki/methods/dagger.md',
        'wiki/methods/diffusion-policy.md',
        'wiki/methods/action-chunking.md'
      ])
    },
    'rl-locomotion': {
      segments: new Set([
        'locomotion', 'gait', 'walking', 'swing', 'stance', 'ppo', 'sac',
        'reinforcement', 'rl', 'amp', 'deepmimic'
      ]),
      ids: mergeIds('rl-locomotion', [
        'wiki/overview/hub-locomotion.md',
        'wiki/overview/hub-learning.md',
        'wiki/concepts/mdp-pomdp.md',
        'wiki/methods/reinforcement-learning.md'
      ])
    },
    'loco-manipulation': {
      segments: new Set([
        'loco-manip', 'loco-manipulation', 'locomanip', 'loco_manip',
        'mobile-manip', 'mobile-manipulation', 'whole-body-manip',
        'whole-body-manipulation', 'locomanipulation', 'ultra-survey',
        'humanoidmimicgen', 'resmimic', 'visualmimic', 'halomi', 'coordex',
        'splitadapter'
      ]),
      ids: mergeIds('loco-manipulation', [
        'wiki/tasks/loco-manipulation.md',
        'wiki/tasks/ultra-survey.md',
        'wiki/concepts/whole-body-coordination.md',
        'wiki/entities/paper-resmimic.md',
        'wiki/entities/paper-humanoidmimicgen.md',
        'wiki/entities/paper-notebook-visualmimic.md',
        'wiki/entities/paper-halomi-humanoid-loco-manipulation.md',
        'wiki/entities/paper-coordex-dexterous-humanoid-loco-manipulation.md',
        'wiki/entities/paper-splitadapter-load-aware-loco-manipulation.md',
        'wiki/entities/paper-pilot-perceptive-loco-manipulation.md',
        'wiki/entities/paper-steerwbc.md',
        'wiki/entities/paper-awkn-mark.md',
        'wiki/entities/current-robotics-curr0.md',
        'wiki/entities/flexion-reflect-v1.md'
      ])
    },
    'humanoid-soccer': {
      segments: new Set([
        'soccer', 'football', 'robocup', 'goalkeeper', 'striker', 'ball',
        'soccerdiffusion', 'humanoidarena', 'robonaldo', 'socc'
      ]),
      ids: mergeIds('humanoid-soccer', [
        'wiki/entities/paper-notebook-soccerdiffusion-toward-learning-end-to-end-human.md',
        'wiki/entities/paper-humanoidarena.md',
        'wiki/entities/paper-hrl-stack-26-learning-vision-driven-reactive-socc.md',
        'wiki/entities/smplolympics.md'
      ])
    },
    'motion-retargeting': {
      segments: new Set([
        'retargeting', 'retarget', 'gmr', 'nmr', 'reactor', 'sonic',
        'exoactor', 'spider', 'wilor', 'mocap', 'keyframe', 'animation',
        'freemocap', 'fairmotion', 'omniretarget'
      ]),
      ids: mergeIds('motion-retargeting', [
        'wiki/overview/hub-motion-retargeting.md',
        'wiki/overview/hub-data-pipeline.md',
        'wiki/concepts/motion-retargeting.md',
        'wiki/concepts/motion-retargeting-pipeline.md',
        'wiki/concepts/motion-data-quality.md',
        'wiki/methods/motion-retargeting-gmr.md',
        'wiki/comparisons/gmr-vs-nmr-vs-reactor.md',
        'wiki/comparisons/humanoid-reference-motion-datasets.md',
        'wiki/entities/amass.md',
        'wiki/entities/freemocap.md',
        'wiki/entities/fairmotion.md',
        'wiki/entities/lafan1-dataset.md',
        'wiki/entities/paper-unirig-2504-12451.md'
      ])
    },
    'humanoid-swarm-performance': {
      segments: new Set([
        'swarm', 'multi-robot', 'formation', 'choreography', 'performance',
        'coordination', 'crazyswarm', 'teamplay', 'teamhoi', 'marl'
      ]),
      ids: mergeIds('humanoid-swarm-performance', [
        'wiki/entities/crazyswarm2.md',
        'wiki/entities/paper-bfm-23-teamplay.md',
        'wiki/entities/paper-amp-survey-17-teamhoi.md',
        'wiki/concepts/humanoid-multi-robot-coordination.md',
        'wiki/comparisons/ctde-vs-decentralized-marl.md'
      ])
    },
    'car-racing': {
      excludeSegments: new Set(['driftworld', 'drifting-action-head']),
      segments: new Set([
        'car-racing', 'f1tenth', 'drifting', 'drift-drl', 'xcar-rlgpu',
        'gt-sophy', 'barc', 'mppi', 'tire-dynamics', 'friction-circle',
        'autorally', 'carla', 'racer'
      ]),
      ids: mergeIds('car-racing', [
        'wiki/tasks/autonomous-car-racing.md',
        'wiki/concepts/vehicle-tire-dynamics-friction-circle.md',
        'wiki/concepts/autonomous-drifting-control.md',
        'wiki/comparisons/grip-racing-vs-drifting-control.md',
        'wiki/entities/paper-gt-sophy.md',
        'wiki/overview/racing-drift-rl-open-source-landscape.md',
        'wiki/entities/f1tenth-gym.md',
        'wiki/entities/barc.md',
        'wiki/entities/drift-drl.md',
        'wiki/entities/xcar-rlgpu.md',
        'wiki/entities/carla.md',
        'wiki/entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md',
        'wiki/methods/mppi.md',
        'wiki/methods/time-optimal-path-parameterization.md',
        'wiki/overview/autonomous-driving-core-algorithms-series.md',
        'wiki/entities/paper-diffusion-planner-autonomous-driving.md',
        'wiki/entities/acados.md',
        'wiki/entities/osqp.md',
        'wiki/methods/nonlinear-model-predictive-control.md',
        'wiki/methods/sac.md'
      ])
    },
    'drone-racing': {
      segments: new Set([
        'drone-racing', 'quadrotor', 'multirotor', 'flightmare',
        'pybullet-drones', 'betaflight', 'px4', 'monorace',
        'diffdreamer', 'swift-drone', 'swarmnxt', 'crazyswarm', 'quad-swarm'
      ]),
      ids: mergeIds('drone-racing', [
        'wiki/tasks/autonomous-drone-racing.md',
        'wiki/concepts/quadrotor-differential-flatness.md',
        'wiki/entities/paper-swift-drone-racing.md',
        'wiki/entities/paper-monorace-champion-level-drone-racing.md',
        'wiki/entities/paper-diffdreamer-quadrotor.md',
        'wiki/entities/paper-rl-vs-gc.md',
        'wiki/comparisons/rl-vs-geometric-control.md',
        'wiki/entities/flightmare.md',
        'wiki/entities/gym-pybullet-drones.md',
        'wiki/entities/betaflight.md',
        'wiki/entities/px4-autopilot.md',
        'wiki/entities/paper-mighty-hermite-spline-trajectory-planning.md',
        'wiki/entities/paper-swarmnxt.md',
        'wiki/entities/paper-sa-2603-06228-low-latency-event-based-object-detection-with.md',
        'wiki/entities/paper-flap-fov-active-perception-3d-navigation.md',
        'wiki/overview/multirotor-simulation-planning-control-stack.md',
        'wiki/entities/ego-planner-swarm.md',
        'wiki/entities/crazyswarm2.md',
        'wiki/entities/quad-swarm-rl.md'
      ])
    },
    'sim2real': {
      segments: new Set([
        'sim2real', 'sim-to-real', 'domain', 'randomization', 'system-id',
        'sysid', 'residual', 'adaptation', 'physics-fidelity',
        'domain-randomization', 'privileged-training', 'curriculum-learning'
      ]),
      ids: mergeIds('sim2real', [
        'wiki/overview/hub-sim2real.md',
        'wiki/overview/hub-physics-fidelity.md',
        'wiki/concepts/sim2real.md',
        'wiki/queries/simulation-physics-fidelity.md',
        'wiki/concepts/domain-randomization.md',
        'wiki/concepts/privileged-training.md',
        'wiki/concepts/curriculum-learning.md',
        'wiki/concepts/system-identification.md',
        'wiki/methods/sim2real-joint-sysid-experiment-design.md',
        'wiki/concepts/sim-vs-real-eval-gap.md',
        'wiki/queries/sim2real-checklist.md'
      ])
    },
    'humanoid-boxing': {
      segments: new Set([
        'boxing', 'combat', 'adversarial', 'sparring', 'punch',
        'robostriker', 'smplolympics', 'urkl'
      ]),
      ids: mergeIds('humanoid-boxing', [
        'wiki/entities/paper-notebook-robostriker.md',
        'wiki/entities/rek.md',
        'wiki/entities/urkl.md',
        'wiki/entities/smplolympics.md',
        'wiki/entities/paper-notebook-towards-motion-turing-test.md',
        'wiki/entities/paper-hrl-stack-41-safefall.md'
      ])
    },
    'bfm': {
      segments: new Set([
        'bfm', 'behavior-foundation', 'ase', 'phc', 'wbt', 'motion-tracking',
        'shadowing', 'whole-body-tracking', 'beyondmimic', 'deepmimic'
      ]),
      ids: mergeIds('bfm', [
        'wiki/overview/hub-wbt.md',
        'wiki/concepts/behavior-foundation-model.md',
        'wiki/concepts/whole-body-tracking-pipeline.md',
        'wiki/methods/deepmimic.md',
        'wiki/methods/amp-reward.md',
        'wiki/queries/humanoid-motion-tracking-method-selection.md'
      ])
    },
    'embodied-eval': {
      segments: new Set([
        'eval', 'evaluation', 'benchmark', 'bench', 'leaderboard', 'judge',
        'ewmbench', 'worldscore', 'robodojo', 'dexbench', 'humantracker',
        'trackerlab'
      ]),
      ids: mergeIds('embodied-eval', [
        'wiki/overview/hub-embodied-eval-benchmark.md',
        'wiki/queries/embodied-eval-benchmark-selection-loop.md',
        'wiki/concepts/sim-vs-real-eval-gap.md',
        'wiki/concepts/simulation-evaluation-infrastructure.md',
        'wiki/entities/rlbench.md',
        'wiki/entities/paper-daily-omni.md',
        'wiki/entities/paper-mmhu.md',
        'wiki/entities/paper-harnesseval-w.md',
        'wiki/entities/paper-worldecho-worldsync.md',
        'wiki/entities/paper-softvtbench.md',
        'wiki/entities/paper-imitator-game.md',
        'wiki/entities/paper-bet4sim2real.md',
        'wiki/entities/paper-reflexvla.md',
        'wiki/entities/paper-robosynchallenge.md',
        'wiki/entities/paper-sa-2606-15032-how-should-world-models-be-evaluated-for-embodie.md',
        'wiki/entities/xpolicylab.md',
        'wiki/concepts/motion-control-policy-evaluation-metrics.md',
        'wiki/tasks/locomotion.md',
        'wiki/concepts/whole-body-tracking-pipeline.md',
        'wiki/queries/humanoid-motion-tracking-method-selection.md'
      ])
    },
    'perceptive-locomotion': {
      segments: new Set([
        'perceptive', 'parkour', 'stair', 'terrain', 'elevation', 'obstacle',
        'vision-locomotion', 'extreme-parkour', 'dreamwaq', 'footstep'
      ]),
      ids: mergeIds('perceptive-locomotion', [
        'wiki/overview/hub-vision-backbone.md',
        'wiki/entities/extreme-parkour.md',
        'wiki/entities/dreamwaq-plus.md',
        'wiki/entities/paper-mda-depth-ambiguity.md',
        'wiki/concepts/footstep-planning.md',
        'wiki/concepts/hierarchical-quadruped-navigation-stack.md'
      ])
    },
    'agentic-robotics': {
      segments: new Set([
        'agentic-robot', 'agentic-robotics', 'agentic-manipulation', 'paper-agentic-',
        'robot-agent-harness', 'harness-vla', 'robo-harness', 'roboharness',
        'contact-harness', 'guava-harness', 'x-harness', 'saycan', 'codeaspolicies',
        'variational-automation', 'vabar', 'gap-graph-as-policy', 'apple-amp1',
        'pear-robot-use-rl', 'enpire', 'harbor', 'roboclaw', 'rosclaw'
      ]),
      ids: mergeIds('agentic-robotics', [
        'wiki/comparisons/agent-planning-feedback-vs-deterministic-workflow.md',
        'wiki/comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md',
        'wiki/comparisons/agentic-robotics-six-paths-2026.md',
        'wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md',
        'wiki/concepts/agent-memory-and-dreaming.md',
        'wiki/concepts/ai-agent-evaluation.md',
        'wiki/concepts/behavior-tree-vla-orchestration.md',
        'wiki/concepts/embodied-three-layer-control-architecture.md',
        'wiki/concepts/llm-os-karpathy.md',
        'wiki/concepts/llm-robotics-control-interfaces.md',
        'wiki/concepts/variational-automation.md',
        'wiki/entities/paper-acap.md',
        'wiki/entities/paper-agentic-2602-04157.md',
        'wiki/entities/paper-agentic-2602-09153.md',
        'wiki/entities/paper-agentic-2602-10116.md',
        'wiki/entities/paper-agentic-2602-12281.md',
        'wiki/entities/paper-agentic-2602-13081.md',
        'wiki/entities/paper-agentic-2602-13193.md',
        'wiki/entities/paper-agentic-2602-13591.md',
        'wiki/entities/paper-agentic-2602-18397.md',
        'wiki/entities/paper-agentic-2602-19983.md',
        'wiki/entities/paper-agentic-2602-20323.md',
        'wiki/entities/paper-agentic-2602-21198.md',
        'wiki/entities/paper-agentic-2602-21670.md',
        'wiki/entities/paper-agentic-2602-22474.md',
        'wiki/entities/paper-agentic-2603-02623.md',
        'wiki/entities/paper-agentic-2603-02669.md',
        'wiki/entities/paper-agentic-2603-04466.md',
        'wiki/entities/paper-agentic-2603-05185.md',
        'wiki/entities/paper-agentic-2603-07892.md',
        'wiki/entities/paper-agentic-2603-11558.md',
        'wiki/entities/paper-agentic-2603-12939.md',
        'wiki/entities/paper-agentic-2603-13528.md',
        'wiki/entities/paper-agentic-2603-14371.md',
        'wiki/entities/paper-agentic-2603-20711.md',
        'wiki/entities/paper-agentic-2603-22435.md',
        'wiki/entities/paper-agentic-2603-26997.md',
        'wiki/entities/paper-agentic-2604-05427.md',
        'wiki/entities/paper-agentic-2604-07395.md',
        'wiki/entities/paper-agentic-2604-11975.md',
        'wiki/entities/paper-agentic-2604-18271.md',
        'wiki/entities/paper-agentic-2604-25788.md',
        'wiki/entities/paper-agentic-2605-02600.md',
        'wiki/entities/paper-agentic-2605-09423.md',
        'wiki/entities/paper-agentic-2605-10921.md',
        'wiki/entities/paper-agentic-2605-11951.md',
        'wiki/entities/paper-agentic-2605-13119.md',
        'wiki/entities/paper-agentic-2605-26637.md',
        'wiki/entities/paper-agentic-2606-01672.md',
        'wiki/entities/paper-agentic-2606-05395.md',
        'wiki/entities/paper-agentic-2606-07723.md',
        'wiki/entities/paper-agentic-2606-08094.md',
        'wiki/entities/paper-agentic-2606-10267.md',
        'wiki/entities/paper-agentic-2606-10577.md',
        'wiki/entities/paper-agentic-2606-13578.md',
        'wiki/entities/paper-agentic-2606-16458.md',
        'wiki/entities/paper-agentic-2606-18247.md',
        'wiki/entities/paper-agentic-robotics-controlled-study.md',
        'wiki/entities/paper-apple-amp1.md',
        'wiki/entities/paper-bapl-boundary-aware-policy-learning.md',
        'wiki/entities/paper-cats-tactile-supervisor.md',
        'wiki/entities/paper-contact-harness.md',
        'wiki/entities/paper-dtu-bench.md',
        'wiki/entities/paper-embodied-explore-gym.md',
        'wiki/entities/paper-embodiedbrain-3d-visual-harness.md',
        'wiki/entities/paper-enpire.md',
        'wiki/entities/paper-envisioning-agentic-robotics.md',
        'wiki/entities/paper-eureka-llm-reward-design.md',
        'wiki/entities/paper-eva-self-improving-embodied-agents.md',
        'wiki/entities/paper-eventvla-visual-evidence-memory.md',
        'wiki/entities/paper-evipilot.md',
        'wiki/entities/paper-gap-graph-as-policy.md',
        'wiki/entities/paper-guava-harness.md',
        'wiki/entities/paper-harbor.md',
        'wiki/entities/paper-harness-vla.md',
        'wiki/entities/paper-hi-robot.md',
        'wiki/entities/paper-hiphys-rsi.md',
        'wiki/entities/paper-innata-0.md',
        'wiki/entities/paper-levels-of-embodied-intelligence.md',
        'wiki/entities/paper-lfp-vla-language-steering.md',
        'wiki/entities/paper-neso.md',
        'wiki/entities/paper-pai-2209-07753-codeaspolicies.md',
        'wiki/entities/paper-pear-robot-use-rl.md',
        'wiki/entities/paper-pyrua-dex.md',
        'wiki/entities/paper-rcl-2511-14759-0-6-a-vla-that-learns-from-experience.md',
        'wiki/entities/paper-real-time-chunking.md',
        'wiki/entities/paper-robo-harness.md',
        'wiki/entities/paper-roboescape.md',
        'wiki/entities/paper-roboevo2-2611-34675.md',
        'wiki/entities/paper-roboharness-rl.md',
        'wiki/entities/paper-robolineage.md',
        'wiki/entities/paper-robolivemem.md',
        'wiki/entities/paper-roma-vlm-policy.md',
        'wiki/entities/paper-saycan.md',
        'wiki/entities/paper-seek.md',
        'wiki/entities/paper-solve-sparse-keyposes.md',
        'wiki/entities/paper-string-schema-thinking-robot-agent.md',
        'wiki/entities/paper-towards-agentic-robots-survey.md',
        'wiki/entities/paper-vabar-variational-automation-benchmark.md',
        'wiki/entities/paper-wb-rsi.md',
        'wiki/entities/paper-x-harness.md',
        'wiki/entities/paw-agentic-robotics-fable.md',
        'wiki/entities/paw-reality-check.md',
        'wiki/entities/robolab.md',
        'wiki/entities/robosimstudio.md',
        'wiki/methods/agent-tool-use-interface.md',
        'wiki/methods/agentic-manipulation-policies.md',
        'wiki/methods/aspire.md',
        'wiki/methods/embodied-agent-benchmarking.md',
        'wiki/methods/enpire.md',
        'wiki/methods/robot-agent-harness.md',
        'wiki/overview/awesome-agentic-robots-node-index.md',
        'wiki/queries/embodied-fm-taxonomy-loop.md',
        'wiki/queries/real-robot-policy-autoresearch-harness.md'
      ])
    },
    'motion-generation': {
      segments: new Set([
        'motion-generation', 'motion-diffusion', 'mdm', 'text-to-motion',
        'generative-motion', 'human-motion', 'humanml', 'humanml3d',
        'motion-x', 'posescript', 'kimodo', 'physdiff', 'phygile',
        'omnicontrol', 'hy-motion', 'genmo', 'dimos', 'motionbricks',
        'in-betweening'
      ]),
      ids: mergeIds('motion-generation', [
        'wiki/methods/diffusion-motion-generation.md',
        'wiki/comparisons/hy-motion-vs-genmo-vs-kimodo.md',
        'wiki/entities/awesome-text-to-motion-zilize.md',
        'wiki/entities/dataset-bfm-humanml3d.md',
        'wiki/entities/dataset-bfm-kit-ml.md',
        'wiki/entities/dataset-bfm-babel.md',
        'wiki/entities/dataset-bfm-motion-x.md',
        'wiki/entities/dataset-bfm-posescript.md',
        'wiki/entities/kimodo.md',
        'wiki/entities/ardy.md',
        'wiki/entities/gen2humanoid.md',
        'wiki/entities/paper-phygile.md',
        'wiki/entities/paper-dimos-human-scene-motion-synthesis.md',
        'wiki/entities/paper-omg-omni-modal-humanoid-control.md',
        'wiki/entities/paper-gpc-generative-pretrained-controllers.md',
        'wiki/entities/paper-muninn-trajectory-diffusion-acceleration.md',
        'wiki/entities/paper-heracles-humanoid-diffusion.md'
      ])
    },
    'robotics-diffusion-dit-flow': {
      /* 只用 diffusion-policy 做路径命中：flow-matching / diffusion-transformer 会误伤位姿估计与自动驾驶 WAM 页，改为显式 ids。 */
      segments: new Set(['diffusion-policy']),
      ids: mergeIds('robotics-diffusion-dit-flow', [
        'wiki/methods/diffusion-policy.md',
        'wiki/methods/action-chunking.md',
        'wiki/concepts/diffusion-model.md',
        'wiki/concepts/diffusion-transformer.md',
        'wiki/concepts/flow-matching-embodied-policy.md',
        'wiki/concepts/receding-horizon-policy-execution.md',
        'wiki/overview/mit-flow-matching-diffusion-2026.md',
        'wiki/entities/paper-diffusion-policy.md',
        'wiki/entities/paper-dit-scalable-diffusion-transformers.md',
        'wiki/entities/paper-robotic-dit-ingredients-dit-block-policy.md',
        'wiki/entities/paper-scaledp-scaling-diffusion-transformer-policy.md',
        'wiki/entities/paper-rdt-1b.md',
        'wiki/entities/paper-dita-scaling-diffusion-transformer-vla.md',
        'wiki/entities/paper-flow-matching-generative-modeling.md',
        'wiki/entities/paper-freqfm-vla-flow-matching.md',
        'wiki/entities/paper-notebook-flow-matching-imitation-learning-for-multi-suppo.md',
        'wiki/entities/paper-pi0.md',
        'wiki/entities/paper-hrl-stack-34-gr00t-n1.md',
        'wiki/entities/paper-gr00t-n1-5.md',
        'wiki/entities/isaac-gr00t.md'
      ])
    },
    'vla': {
      communities: new Set(['community-vla']),
      segments: new Set([
        'vla', 'vision-language-action', 'openvla', 'rt-2', 'pi0', 'gr00t',
        'foundation-policy'
      ]),
      ids: mergeIds('vla', [
        'wiki/overview/hub-vla.md',
        'wiki/overview/hub-embodied-foundation-model.md',
        'wiki/overview/hub-vision-backbone.md',
        'wiki/entities/amazon-far-ora-roma.md',
        'wiki/methods/vla.md',
        'wiki/queries/embodied-fm-taxonomy-loop.md'
      ])
    },
    'real2sim': {
      segments: new Set([
        'real2sim', 'real-to-sim', 'gaussian', 'splatting', '3dgs',
        'reconstruction', 'digital-twin', 'nerf', 'simfoundry', 'articraft',
        'aholo', 'gs-playground'
      ]),
      ids: mergeIds('real2sim', [
        'wiki/entities/paper-agentic-real2sim.md',
        'wiki/entities/paper-simfoundry-real2sim-scene-generation.md',
        'wiki/entities/articraft.md',
        'wiki/entities/aholo-viewer.md',
        'wiki/entities/gs-playground.md',
        'wiki/entities/spark-3dgs-renderer.md',
        'wiki/comparisons/spark-vs-aholo-web-3dgs-renderers.md',
        'wiki/concepts/video-as-simulation.md'
      ])
    },
    'embodied-data': {
      segments: new Set([
        'data', 'datasets', 'datakit', 'dataeval', 'flywheel', 'lerobot',
        'egoscale', 'humannet', 'dataset-bfm', 'data-collection',
        'data-pipeline', 'data-cleaning', 'data-quality', 'data-augmentation',
        'auto-labeling', 'open-x-embodiment', 'scaling-law'
      ]),
      ids: mergeIds('embodied-data', [
        'wiki/overview/hub-data-pipeline.md',
        'wiki/concepts/embodied-data-cleaning.md',
        'wiki/concepts/embodied-scaling-laws.md',
        'wiki/concepts/motion-data-quality.md',
        'wiki/concepts/open-x-embodiment.md',
        'wiki/methods/auto-labeling-pipelines.md',
        'wiki/methods/generative-data-augmentation.md',
        'wiki/queries/humanoid-robot-data-collection-landscape.md',
        'wiki/queries/humanoid-training-data-pipeline.md',
        'wiki/comparisons/humanoid-reference-motion-datasets.md',
        'wiki/entities/paper-data-pyramid-embodied-manipulation.md',
        'wiki/entities/paper-focus-observability.md',
        'wiki/entities/paper-open-x-embodiment.md',
        'wiki/entities/humanoid-everyday-dataset.md',
        'wiki/entities/agibot-world-2026.md',
        'wiki/entities/amass.md',
        'wiki/entities/handumi.md',
        'wiki/entities/paper-bifrost-umi.md',
        'wiki/entities/perceptron-isaac-05.md'
      ])
    },
    'icl': {
      segments: new Set([
        'icl', 'in-context', 'one-shot', 'test-time'
      ]),
      ids: mergeIds('icl', [
        'wiki/concepts/foundation-policy.md',
        'wiki/concepts/llm-robotics-control-interfaces.md',
        'wiki/methods/imitation-learning.md',
        'wiki/methods/pi07-policy.md',
        'wiki/queries/embodied-fm-taxonomy-loop.md',
        'wiki/entities/anthropic-embody.md',
        'wiki/entities/paper-behavior-prompting-policy.md',
        'wiki/entities/paper-imitator-game.md',
        'wiki/entities/paper-zero-wam.md',
        'wiki/entities/qwen-robot-manip.md',
        'wiki/entities/skild-s1.md'
      ])
    },
    'cross-embodiment': {
      segments: new Set([
        'cross-embodiment', 'cross-embod', 'x-embodiment', 'cross-humanoid',
        'across-morphologies', 'embodiment-aware', 'any2any'
      ]),
      ids: mergeIds('cross-embodiment', [
        'wiki/concepts/embodied-foundation-model-hardware-codesign.md',
        'wiki/concepts/embodied-scaling-laws.md',
        'wiki/concepts/strong-pair-data.md',
        'wiki/concepts/whole-body-tracking-pipeline.md',
        'wiki/methods/uhas-unified-hand-action-space.md',
        'wiki/entities/paper-emergent-transfer-cross-config.md',
        'wiki/entities/generalist-gen1-thousand-hands.md',
        'wiki/entities/paper-greenwam.md',
        'wiki/entities/qwen-robot-manip.md',
        'wiki/entities/paper-ucag-p.md',
        'wiki/entities/paper-easg-vlm-native-action-model.md',
        'wiki/entities/paper-advdex.md',
        'wiki/entities/paper-latent-actions-matter.md',
        'wiki/entities/paper-urdd-universal-robot-description-directory.md',
        'wiki/entities/paper-octo.md',
        'wiki/entities/paper-hrl-stack-34-gr00t-n1.md',
        'wiki/entities/paper-x-wbc.md',
        'wiki/entities/paper-recmorph.md',
        'wiki/entities/paper-hodge-morphology-priors-quadruped-degradation.md',
        'wiki/entities/paper-crossbfm-shared-latent-behavior.md',
        'wiki/entities/paper-locoformer.md',
        'wiki/entities/paper-up-osi-universal-policy-online-sysid.md',
        'wiki/entities/paper-shape-your-body-value-gradient-design.md',
        'wiki/entities/paper-transformer-transformer.md',
        'wiki/entities/paper-rcl-1910-11215-robonet-large-scale-multi-robot-learning.md',
        'wiki/entities/xiaomi-robotics-1.md',
        'wiki/entities/paper-xmorph.md',
        'wiki/entities/paper-human-demos-object-retargeting.md',
        'wiki/entities/paper-egojepa-egocentric-latent-action.md',
        'wiki/entities/paper-last-hd-latent-physical-reasoning.md',
        'wiki/entities/paper-h2r-bench.md',
        'wiki/entities/paper-human2dex-wrist-centric-dexterous.md',
        'wiki/entities/reward-ai-om1.md',
        'wiki/entities/paper-sonic-transfer.md',
        'wiki/entities/paper-trace-humanoid-transfer.md',
        'wiki/entities/paper-morphact.md',
        'wiki/entities/gemini-robotics.md'
      ])
    },
    'wam': {
      segments: new Set([
        'wam', 'world-action', 'world-model', 'worldmodel', 'video-prediction',
        'imagination', 'cosmos', 'dreamer', 'physisforcing', 'dynawm',
        'dreamsteer'
      ]),
      ids: mergeIds('wam', [
        'wiki/overview/hub-embodied-foundation-model.md',
        'wiki/overview/hub-embodied-eval-benchmark.md',
        'wiki/concepts/world-action-models.md',
        'wiki/queries/embodied-eval-benchmark-selection-loop.md',
        'wiki/entities/cosmos-3.md',
        'wiki/entities/lumo-2.md',
        'wiki/entities/dexmal-dw05.md',
        'wiki/entities/xiaomi-robotics-u0.md',
        'wiki/entities/paper-dit4dit-video-action-model.md',
        'wiki/entities/paper-dreamsteer-vla-deployment-steering.md',
        'wiki/entities/paper-dynawm-vla-online-correction.md',
        'wiki/entities/paper-gigaworld-1-policy-evaluation.md',
        'wiki/entities/paper-physisforcing.md'
      ])
    }
  };

  /* 路线展示元信息（emoji + 简称 + 路线锚点 + 导读），与 graph.html chips 顺序一致。 */
  /* label 统一为「中文（English）」（全角括号，与社区命名 schema/naming.md 一致），全站路线 chip / 徽标 / 统计图共用。 */
  var DEPTH_META = {
    'motion-control': {
      icon: 'compass',
      label: '主路线-运动控制与 Physical AI（Motion Control & Physical AI）',
      wikiPath: DEPTH_HUB_IDS['motion-control'],
      description: '运动控制 → 物理智能全栈成长路线：L−1 全景 → L0–L7 运动控制主干 → L8–L12 Transformer / 动作生成 / VLA / 世界模型 / 部署。'
    },
    'pcb-design': {
      icon: 'pcb',
      label: 'PCB 设计（PCB Design）',
      wikiPath: DEPTH_HUB_IDS['pcb-design'],
      description: '从电路基础到驱动板设计，第一块板就要做断电检查和限流验证。'
    },
    'teleoperation': {
      icon: 'gamepad',
      label: '遥操作（Teleoperation）',
      wikiPath: DEPTH_HUB_IDS.teleoperation,
      description: '人形全身与手指遥操作，采集高质量示范数据并支持实时接管。'
    },
    'state-estimation': {
      icon: 'heart-pulse',
      label: '状态估计与多传感器融合（State Estimation）',
      wikiPath: DEPTH_HUB_IDS['state-estimation'],
      description: '用惯导与足接触估计速度，检验滑移对控制的影响。'
    },
    'motion-planning': {
      icon: 'map-route',
      label: '运动规划与轨迹生成（Motion Planning）',
      wikiPath: DEPTH_HUB_IDS['motion-planning'],
      description: '生成避障轨迹，检查时序、跟踪与重规划。'
    },
    'rocket-landing': {
      icon: 'rocket',
      label: '火箭回收控制（Rocket Landing）',
      wikiPath: DEPTH_HUB_IDS['rocket-landing'],
      description: '动力下降制导 → 无损凸化 → 6-DoF 序列凸化 → 推力矢量姿态 → 导航与机载求解 → 全剖面回收。'
    },
    'torque-motor-design': {
      icon: 'motor',
      label: '力矩电机设计（Torque Motor Design）',
      wikiPath: DEPTH_HUB_IDS['torque-motor-design'],
      description: '从任务指标到电磁热、FOC 力矩闭环与可验收关节模组。'
    },
    'classical-control': {
      icon: 'ruler-angle',
      label: '传统控制（Classical Control）',
      wikiPath: DEPTH_HUB_IDS['classical-control'],
      description: 'LIP/ZMP → Centroidal → MPC → TSID/WBC 的 model-based 主干。'
    },
    'humanoid-hardware-design': {
      icon: 'wrench',
      label: '整机硬件（Humanoid Hardware）',
      wikiPath: DEPTH_HUB_IDS['humanoid-hardware-design'],
      description: '从指标预算到整机验收，分别测量急停回路响应和机构停止距离。'
    },
    'robot-modeling-digital-twin': {
      icon: 'digital-twin',
      label: '机器人建模与数字孪生（Robot Modeling & Digital Twin）',
      wikiPath: DEPTH_HUB_IDS['robot-modeling-digital-twin'],
      description: 'CAD 准备 → URDF/MJCF/SDF/OpenUSD → 物理与闭链 → 仿真三层 → 标定 V&V → SIL/HIL 与数字孪生。'
    },
    'realtime-systems': {
      icon: 'clock',
      label: '机器人实时系统与部署工程（Real-Time Systems and Deployment）',
      wikiPath: DEPTH_HUB_IDS['realtime-systems'],
      description: '检查控制时限、指令过期、保护接管与版本回退。'
    },
    'safe-control': {
      icon: 'shield',
      label: '安全控制（Safe Control）',
      wikiPath: DEPTH_HUB_IDS['safe-control'],
      description: 'CLF / CBF / Safe RL：把可证明安全约束接进控制与学习环。'
    },
    'rsi': {
      icon: 'cycle',
      label: '递归自我改进（RSI）',
      wikiPath: DEPTH_HUB_IDS.rsi,
      description: '递归自我改进：记忆 → 权重 → 打分器 → harness → 研究过程的逐层自改进闭环。'
    },
    'contact-manipulation': {
      icon: 'gripper',
      label: '接触操作（Contact Manipulation）',
      wikiPath: DEPTH_HUB_IDS['contact-manipulation'],
      description: '装配、插拔、双臂协同等接触丰富操作与力控闭环。'
    },
    'navigation': {
      icon: 'nav-map',
      label: '导航（Navigation）',
      wikiPath: DEPTH_HUB_IDS.navigation,
      description: 'SLAM → Nav2 → VLN → 导航 VLA：定位、规划与语义导航。'
    },
    'model-architecture': {
      icon: 'blocks',
      label: '模型架构（Model Architecture）',
      wikiPath: DEPTH_HUB_IDS['model-architecture'],
      description: '骨干族谱 → 感知编码 → 动作头 → 多模态基座 → 规模与部署的网络结构选型。'
    },
    'multi-robot-collaboration': {
      icon: 'multi-robot',
      label: '双/多机器人协作（Multi-Robot Collaboration）',
      wikiPath: DEPTH_HUB_IDS['multi-robot-collaboration'],
      description: '协作谱系与架构选型 → 闭链协同搬运力学 → 多机系统（人形/移动臂/UAV）→ MARL/世界模型 → 通信规划与车队安全部署。'
    },
    'imitation-learning': {
      icon: 'graduation',
      label: '模仿学习（Imitation Learning）',
      wikiPath: DEPTH_HUB_IDS['imitation-learning'],
      description: '从人类演示学习技能：BC / ACT / Diffusion Policy 与数据管线。'
    },
    'rl-locomotion': {
      icon: 'walk',
      label: '强化学习运动控制（RL Locomotion）',
      wikiPath: DEPTH_HUB_IDS['rl-locomotion'],
      description: '用强化学习驱动人形 locomotion 与多地形步态。'
    },
    'loco-manipulation': {
      icon: 'robot-arm',
      label: '移动操作（Loco-Manipulation）',
      wikiPath: DEPTH_HUB_IDS['loco-manipulation'],
      description: '边走边动手的移动操作：全身协调与接触任务。'
    },
    'humanoid-soccer': {
      icon: 'soccer',
      label: '人形足球（Humanoid Soccer）',
      wikiPath: DEPTH_HUB_IDS['humanoid-soccer'],
      description: '全向行走 → 感知踢球 → 多机战术的整场比赛能力。'
    },
    'motion-retargeting': {
      icon: 'retarget',
      label: '动作重定向（Motion Retargeting）',
      wikiPath: DEPTH_HUB_IDS['motion-retargeting'],
      description: '把人体/动物参考动作映射到异构机器人可执行轨迹。'
    },
    'car-racing': {
      icon: 'car-racing',
      label: 'AI 竞速赛车（Autonomous Car Racing）',
      wikiPath: DEPTH_HUB_IDS['car-racing'],
      description: '轮胎摩擦圆与 TOPP-RA/MPCC/LMPC 抓地竞速，到 MARTY/NMPC/MPPI/DRL 极限漂移与 GT Sophy 博弈。'
    },
    'humanoid-swarm-performance': {
      icon: 'swarm',
      label: '人形群控展演（Swarm Performance）',
      wikiPath: DEPTH_HUB_IDS['humanoid-swarm-performance'],
      description: '在仿真中验证群舞同步、编队避碰与失步恢复，实机仅选做低速排练。'
    },
    'drone-racing': {
      icon: 'drone-racing',
      label: 'AI 竞速无人机（Autonomous Drone Racing）',
      wikiPath: DEPTH_HUB_IDS['drone-racing'],
      description: '用轨迹控制器或竞速策略完成过门仿真与接管测试，受控首飞选做。'
    },
    'cross-embodiment': {
      icon: 'arm-link',
      label: '跨本体迁移（Cross-Embodiment）',
      wikiPath: DEPTH_HUB_IDS['cross-embodiment'],
      description: '一个策略适配不同本体：统一接口 → 形态感知架构 → 多本体混训 → 人→机 → 新本体快速适配。'
    },
    'sim2real': {
      icon: 'sim2real',
      label: '仿真到真机迁移（Sim2Real）',
      wikiPath: DEPTH_HUB_IDS.sim2real,
      description: '用已有控制器或策略做仿真回归，按需重训，具备保护与接管条件后选做实测。'
    },
    'humanoid-boxing': {
      icon: 'boxing',
      label: '人形拳击（Humanoid Boxing）',
      wikiPath: DEPTH_HUB_IDS['humanoid-boxing'],
      description: '自主策略与遥操作任选一条，在仿真中验证保护接管和停机。'
    },
    'icl': {
      icon: 'puzzle',
      label: '具身上下文学习（ICL）',
      wikiPath: DEPTH_HUB_IDS.icl,
      description: '具身上下文学习：读完一条示范就会做新任务，且不更新权重。'
    },
    'bfm': {
      icon: 'brain',
      label: '人形行为基础模型（BFM）',
      wikiPath: DEPTH_HUB_IDS.bfm,
      description: '人形行为基础模型：一个 checkpoint 控住全身协调。'
    },
    'embodied-eval': {
      icon: 'bar-chart',
      label: '具身测评（Embodied Evaluation）',
      wikiPath: DEPTH_HUB_IDS['embodied-eval'],
      description: '认知 → 世界模型 → 策略成功率 → 运控指标 → sim↔real 校准的分层评测验收。'
    },
    'perceptive-locomotion': {
      icon: 'eye-step',
      label: '感知越障（Perceptive Locomotion）',
      wikiPath: DEPTH_HUB_IDS['perceptive-locomotion'],
      description: '对照平地与台阶边缘的感知失效，验证何时能限速盲走、何时应停稳重规划。'
    },
    'agentic-robotics': {
      icon: 'agent-loop',
      label: '智能体机器人（Agentic Robotics）',
      wikiPath: DEPTH_HUB_IDS['agentic-robotics'],
      description: 'Embodied S2 与具身 Harness：工具契约 → 在线编程/技能编排/计算图 → 物理核验与恢复 → 后训练与实时评测。'
    },
    'motion-generation': {
      icon: 'sparkles',
      label: '动作生成（Motion Generation）',
      wikiPath: DEPTH_HUB_IDS['motion-generation'],
      description: '文本/多模态条件的人体与人形动作生成。'
    },
    'robotics-diffusion-dit-flow': {
      icon: 'flow',
      label: '扩散与流匹配策略（Diffusion & Flow Matching）',
      wikiPath: DEPTH_HUB_IDS['robotics-diffusion-dit-flow'],
      description: '按动作去噪机制演进：Diffusion Policy → DiT → RDT → Flow Matching VLA。'
    },
    'vla': {
      icon: 'vla-eye',
      label: '视觉-语言-动作模型（VLA）',
      wikiPath: DEPTH_HUB_IDS.vla,
      description: '视觉-语言-动作统一建模：听懂指令并完成操作任务。'
    },
    'real2sim': {
      icon: 'real2sim',
      label: '真实到仿真（Real2Sim）',
      wikiPath: DEPTH_HUB_IDS.real2sim,
      description: '把真实世界压成可训练/可评测的仿真资产与场景孪生。'
    },
    'embodied-data': {
      icon: 'database',
      label: '具身数据（Embodied Data）',
      wikiPath: DEPTH_HUB_IDS['embodied-data'],
      description: '采集 → 清洗标注 → 格式聚合 → 扩增合成 → 配比与数据飞轮。'
    },
    'wam': {
      icon: 'world-orb',
      label: '世界-动作模型（WAM）',
      wikiPath: DEPTH_HUB_IDS.wam,
      description: '世界–动作模型：出动作前显式预知世界如何变化。'
    }
  };

  function nodeSegments(node) {
    if (node && node._segs) return node._segs;
    var base = ((node && node.id) || '').toLowerCase().replace(/\.md$/, '');
    var segs = new Set(base.split(/[/._-]/).filter(Boolean));
    if (node) node._segs = segs;
    return segs;
  }

  /* 把 id 中的 / . _ - 归一成 '-'，供多 token segment 做子串命中。 */
  function nodePathKey(node) {
    if (node && node._pathKey) return node._pathKey;
    var key = ((node && node.id) || '').toLowerCase().replace(/\.md$/, '').replace(/[/._]+/g, '-');
    if (node) node._pathKey = key;
    return key;
  }

  /* 单 token → 精确词元；含分隔符 → 归一路径子串（兼容 loco-manip / loco-manipulation）。 */
  function segmentHits(node, segs, segment) {
    if (!segment) return false;
    if (/[/._-]/.test(segment)) {
      var needle = String(segment).toLowerCase().replace(/[/._]+/g, '-');
      return needle.length > 0 && nodePathKey(node).indexOf(needle) !== -1;
    }
    return segs.has(segment);
  }

  /* 判定单个节点是否命中某纵深（depthKey 为 'all' 时恒真）。 */
  function matches(node, depthKey) {
    if (depthKey === 'all') return true;
    var cfg = DEPTH_FILTERS[depthKey];
    if (!cfg) return true;
    var segs = nodeSegments(node);
    if (cfg.excludeSegments) {
      for (var ex of cfg.excludeSegments) {
        if (segmentHits(node, segs, ex)) return false;
      }
    }
    if (cfg.ids && cfg.ids.has(node.id)) return true;
    if (cfg.communities && (cfg.communities.has(node.community) || cfg.communities.has(node.community_secondary))) {
      return true;
    }
    if (cfg.segments) {
      for (var seg of cfg.segments) {
        if (segmentHits(node, segs, seg)) return true;
      }
    }
    return false;
  }

  /* 返回节点命中的全部纵深 key 列表（不含 'all'；按 DEPTH_ORDER）。 */
  function depthsForNode(node) {
    var out = [];
    for (var i = 0; i < DEPTH_ORDER.length; i++) {
      var key = DEPTH_ORDER[i];
      if (DEPTH_FILTERS[key] && matches(node, key)) out.push(key);
    }
    return out;
  }

  /* 某纵深的路线锚点路径；无则 null。 */
  function depthHubPath(depthKey) {
    return DEPTH_HUB_IDS[depthKey] || null;
  }

  /* 节点是否为任一纵深（或指定纵深）的路线锚点。 */
  function isDepthHub(node, depthKey) {
    if (!node || !node.id) return false;
    if (depthKey && depthKey !== 'all') {
      return DEPTH_HUB_IDS[depthKey] === node.id;
    }
    for (var k in DEPTH_HUB_IDS) {
      if (DEPTH_HUB_IDS[k] === node.id) return true;
    }
    return false;
  }

  global.RNDepthFilters = {
    DEPTH_ORDER: DEPTH_ORDER,
    DEPTH_FILTERS: DEPTH_FILTERS,
    DEPTH_META: DEPTH_META,
    DEPTH_HUB_IDS: DEPTH_HUB_IDS,
    nodeSegments: nodeSegments,
    nodePathKey: nodePathKey,
    segmentHits: segmentHits,
    matches: matches,
    depthsForNode: depthsForNode,
    depthHubPath: depthHubPath,
    isDepthHub: isDepthHub,
    // 兼容旧名
    TOPIC_FILTERS: DEPTH_FILTERS,
    TOPIC_META: DEPTH_META,
    TOPIC_HUB_IDS: DEPTH_HUB_IDS,
    topicsForNode: depthsForNode,
    topicHubPath: depthHubPath,
    isTopicHub: isDepthHub
  };
  global.RNTopicFilters = global.RNDepthFilters;
})(typeof window !== 'undefined' ? window : this);
