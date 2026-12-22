# Robotics_Notebooks

A robotics technology-stack knowledge base / robotics research and engineering wiki.

**Language:** [简体中文](README.md) | [English](README.en.md)

[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live-brightgreen?logo=github)](https://imchong.github.io/Robotics_Notebooks/)
[![Deploy GitHub Pages](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/pages.yml/badge.svg)](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/pages.yml)
[![Wiki Lint](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/lint.yml/badge.svg)](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/lint.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Knowledge Graph](https://img.shields.io/endpoint?url=https%3A%2F%2Fimchong.github.io%2FRobotics_Notebooks%2Fexports%2Fgraph-badge.json&cacheSeconds=3600)](https://imchong.github.io/Robotics_Notebooks/graph.html)

---

## Live Demo

[![Site walkthrough showing how to find the VLA roadmap, search the wiki, check Q&A sources, inspect a graph node and rotate and zoom the 3D terrain](media/site-demo.gif)](https://imchong.github.io/Robotics_Notebooks/)

- On the **home page**, select **Explore Gateways** to browse roadmaps by topic, company or lab. **Find a project** takes you to the search box, where you can look up wiki pages by keyword. **Knowledge graph** opens the full graph. [Open the live site](https://imchong.github.io/Robotics_Notebooks/)
- Open **AI Knowledge Q&A** with the chat button in the bottom-right corner. Enter a question or choose a starter prompt, then expand the cited excerpts or open the source pages. The GIF shows excerpts returned by the built-in wiki search mode.
- In the **knowledge graph**, nodes represent pages, colors identify technical communities, and edges link related pages. Hover over a node for a summary, or click it to see its connection count, related nodes, and a link to its page. Use the top toolbar to switch between **2D**, **3D Terrain (3D 地形)**, and **3D Spatial (3D 立体)**. Drag to pan in 2D or drag an empty area to orbit in 3D Terrain. Scroll to zoom. In 3D Terrain, peak height reflects node connectivity. Use **Parameters (参数)** to adjust peak height and the viewing angle. [Open the knowledge graph](https://imchong.github.io/Robotics_Notebooks/graph.html)

---

## Who Is This For?

Readers who want to study humanoid robot motion control, reinforcement learning, and imitation learning systematically, then progress to Physical AI (VLA, world models, and real-robot deployment). Some programming experience (Python / C++) and undergraduate-level mathematics are recommended.

Start with the [Motion Control and Physical AI roadmap](roadmap/motion-control.md). [Choose a first experiment](roadmap/motion-control.md#equipment-start) based on what you have available, whether that is a CPU, a trained policy, a controller or access to hardware. Explore one of the [38 specialized paths](roadmap/README.md) when you have a specific question, then bring the results back to the main project.

---

## What Is This Project?

`Robotics_Notebooks` is a **robotics engineering knowledge base**, not just a collection of resources. It organizes the robotics technology stack into interconnected knowledge pages. Each concept is explained in terms of what it is, why it matters, and how it relates to other concepts.

**It is not** a textbook (it does not teach every theory systematically), an unstructured pile of notes (pages have structure and dependencies), or a tool manual.

---

## Where to Start

| Your goal | Start here |
|-----------|------------|
| Explore the knowledge graph visually | [Knowledge Graph](https://imchong.github.io/Robotics_Notebooks/graph.html) |
| Follow a structured learning path | [Motion Control → Full-Stack Physical AI](roadmap/motion-control.md) |
| Follow a failed trial from detection to replay | [Project guide · 7 chapters](https://imchong.github.io/Robotics_Notebooks/roadmap.html?id=roadmap-motion-control#project-video) · [Original course · 24 chapters](roadmap/motion-control.md#roadmap-video) (Chinese narration and captions) |
| Run an experiment on a CPU | [Walking, controller comparison and pick-and-place](examples/roadmap/README.md) · [Calibration, slip feedback and two-robot coordination](examples/roadmap/README.md#elective-labs) |
| Check prerequisites and graduation criteria | [M00–M12 modules](roadmap/motion-control.md#module-map) · [Five levels of evidence](roadmap/motion-control.md#practice-evidence) · [Return to the main project](roadmap/motion-control.md#return-work) |
| Choose a specialized path | [38 paths and 237 stages](roadmap/README.md) · [First reading, task-specific work and research replication](roadmap/README.md#reading-levels) |
| Learn PCB design from scratch and build robot driver, sensor, or controller boards | [PCB Design](roadmap/depth-pcb-design.md) |
| Collect data through teleoperation and control a humanoid in real time (whole body + fingers) | [Teleoperation](roadmap/depth-teleoperation.md) |
| Fuse inertial and contact data and test the effect of slip on tracking | [State Estimation](roadmap/depth-state-estimation.md) |
| Plan collision-free motion and test timing, tracking and replanning | [Motion Planning](roadmap/depth-motion-planning.md) |
| Make a rocket return autonomously and perform a precise vertical landing | [Rocket Landing](roadmap/depth-rocket-landing.md) |
| Design torque-controlled joint motors | [Torque Motor Design](roadmap/depth-torque-motor-design.md) |
| Learn model-based classical control (MPC/WBC) | [Classical Control](roadmap/depth-classical-control.md) |
| Design complete humanoid hardware (mechanics + electronics + communication) | [Humanoid Hardware](roadmap/depth-humanoid-hardware-design.md) |
| Model robots from CAD to physics-verified simulation assets and digital twins | [Robot Modeling & Digital Twin](roadmap/depth-robot-modeling-digital-twin.md) |
| Test deadlines, stale commands, protective takeover and rollback | [Real-Time Systems and Deployment](roadmap/depth-realtime-systems.md) |
| Learn safety-critical control (CLF/CBF) | [Safe Control](roadmap/depth-safe-control.md) |
| Build R&D loops that improve themselves (recursive self-improvement) | [Recursive Self-Improvement (RSI)](roadmap/depth-rsi.md) |
| Build robots for contact-rich manipulation tasks | [Contact Manipulation](roadmap/depth-contact-manipulation.md) |
| Make a robot navigate autonomously from A to B | [Navigation](roadmap/depth-navigation.md) |
| Choose policy network architectures (backbones / action heads / multimodal foundations) | [Model Architecture](roadmap/depth-model-architecture.md) |
| Make multiple robots collaboratively transport payloads, interact, or deploy at fleet scale | [Multi-Robot Collaboration](roadmap/depth-multi-robot-collaboration.md) |
| Learn imitation learning and skill transfer | [Imitation Learning](roadmap/depth-imitation-learning.md) |
| Use reinforcement learning for motion control | [RL Locomotion](roadmap/depth-rl-locomotion.md) |
| Make a robot manipulate objects while walking | [Loco-Manipulation](roadmap/depth-loco-manipulation.md) |
| Make humanoids track a ball, shoot, and compete in matches | [Humanoid Soccer](roadmap/depth-humanoid-soccer.md) |
| Convert human or animal motion into humanoid or quadruped reference trajectories | [Motion Retargeting](roadmap/depth-motion-retargeting.md) |
| Master both non-drifting grip racing and limit-handling autonomous drifting | [Autonomous Car Racing](roadmap/depth-car-racing.md) |
| Coordinate humanoid groups for synchronized dances and formations | [Humanoid Swarm Performance](roadmap/depth-humanoid-swarm-performance.md) |
| Fly high-TWR quadrotors through 3D race gates using onboard vision, planning, and RL | [Autonomous Drone Racing](roadmap/depth-drone-racing.md) |
| Adapt one policy across embodiments (different grippers, robot models, or morphologies) | [Cross-Embodiment Transfer](roadmap/depth-cross-embodiment.md) |
| Deploy simulation-trained policies reliably on real robots | [Sim2Real](roadmap/depth-sim2real.md) |
| Make two humanoid robots spar in a ring | [Humanoid Boxing](roadmap/depth-humanoid-boxing.md) |
| Teach a robot a new task from a single demonstration | [Embodied In-Context Learning (ICL)](roadmap/depth-icl.md) |
| Build whole-body behavioral foundation models for humanoids | [Behavior Foundation Models (BFM)](roadmap/depth-bfm.md) |
| Test whether embodied models (including motion-control models) actually work | [Embodied Evaluation](roadmap/depth-embodied-eval.md) |
| Use terrain perception to cross obstacles | [Perceptive Locomotion](roadmap/depth-perceptive-locomotion.md) |
| Build foundation-model + harness robot systems that plan, call skills, verify physical outcomes, and recover | [Agentic Robotics](roadmap/depth-agentic-robotics.md) |
| Generate humanoid motion with generative models | [Motion Generation](roadmap/depth-motion-generation.md) |
| Understand robotic action policies from diffusion denoising to flow matching | [Diffusion & Flow-Matching Policies](roadmap/depth-robotics-diffusion-dit-flow.md) |
| Make robots follow natural-language instructions | [Vision-Language-Action Models (VLA)](roadmap/depth-vla.md) |
| Turn the real world into simulation assets for training and evaluation | [Real2Sim](roadmap/depth-real2sim.md) |
| Build a deliverable data pipeline for embodied models | [Embodied Data](roadmap/depth-embodied-data.md) |
| Let policies anticipate how actions will change the world | [World-Action Models (WAM)](roadmap/depth-wam.md) |
| Browse every knowledge page | [Site Topics and Full-Site Navigation](https://imchong.github.io/Robotics_Notebooks/hubs.html) (run `make catalog` locally to generate `catalog.md`) |
| Search for a specific concept | [Site Search](https://imchong.github.io/Robotics_Notebooks/) |

> The thirty-eight specialized learning paths are ordered by the **historical date of each field's starting milestone** (matching the order of the home-page buttons): PCB Design (Eisler's printed-circuit patent, 1936) → Teleoperation (Goertz's master-slave manipulator, 1954) → State Estimation (Kalman filtering, 1960) → Motion Planning (A* search, 1968) → Rocket Landing (Apollo Lunar Module powered-descent guidance, 1969) → Torque Motor Design (field-oriented control, FOC, 1971) → Classical Control (ZMP criterion, 1972) → Humanoid Hardware Design (WABOT-1 full-size humanoid, 1973) → Robot Modeling & Digital Twin (Orlandea's ADAMS multibody dynamics simulation, 1973) → Real-Time Systems and Deployment (Liu and Layland on real-time scheduling, 1973) → Safe Control (CLF, 1983) → Recursive Self-Improvement (EURISKO self-modifying heuristics, 1983) → Contact Manipulation (impedance control, 1985) → Navigation (probabilistic SLAM, 1986) → Model Architecture (backpropagation, 1986) → Multi-Robot Collaboration (mechanics of coordinative multi-robot manipulation, ICRA 1987) → Imitation Learning (behavioral cloning, 1988) → Reinforcement Learning (Q-learning, 1989) → Loco-Manipulation (coordinated mobile manipulation, 1994) → Humanoid Soccer (first RoboCup, 1997) → Motion Retargeting (Gleicher's motion retargeting, 1998) → Autonomous Car Racing (DARPA Grand Challenge, 2004) → Humanoid Swarm Performance (540 Alpha 1S robots dancing at the CCTV Spring Festival Gala, 2016) → Autonomous Drone Racing (first IROS Autonomous Drone Racing, 2016) → Cross-Embodiment Transfer (Devin et al.'s modular multi-robot policy transfer, ICRA 2017) → Sim2Real (domain randomization, DR, 2017) → Humanoid Boxing (MuJoCo humanoid adversarial self-play, 2017) → In-Context Learning (One-Shot Imitation Learning, NeurIPS 2017) → Behavior Foundation Models (DeepMimic motion-tracking lineage, 2018) → Embodied Evaluation (RLBench standardized vision-based manipulation benchmark, 2019) → Perceptive Locomotion (the wave of perception-driven policies in the 2020s) → Agentic Robotics (SayCan and Code as Policies, 2022) → Motion Generation (MDM diffusion-based motion generation, 2022) → Diffusion & Flow-Matching Policies (Diffusion Policy, 2023) → Vision-Language-Action Models (RT-2 establishes the VLA paradigm, 2023) → Real2Sim (large-scale reconstruction using 3D Gaussian Splatting, 2023) → Embodied Data (Open X-Embodiment cross-embodiment data aggregation, 2023) → World-Action Models (formalization in World Action Models surveys, 2026). Earlier fields generally have deeper theoretical foundations, while later ones depend more heavily on learning methods and compute.

---

## License

This project is licensed under the [MIT License](LICENSE).

Want to help maintain the knowledge base or contribute new pages? See [CONTRIBUTING.md](CONTRIBUTING.md).

[![Source Coverage](https://img.shields.io/badge/source%20coverage-100%25-green)](docs/checklists/tech-stack-next-phase-checklist-v31.md)

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=ImChong/Robotics_Notebooks&type=Date)](https://imchong.github.io/Robotics_Notebooks/star-history.html)

> Click the chart to open the [interactive Plotly version](https://imchong.github.io/Robotics_Notebooks/star-history.html), where you can zoom and hover for values, and switch between daily star counts, knowledge-node count trends, daily node counts, and specialized-path count trends. GitHub README files do not execute JavaScript, so a static preview is shown here.
