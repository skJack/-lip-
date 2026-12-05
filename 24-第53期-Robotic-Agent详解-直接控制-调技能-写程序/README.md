# 第 53 期 · Robotic Agent 详解

**视频标题**：Robotic Agent 详解：大模型怎么控制机器人

GPT-6 Astra 发布后，Robocurve 只给它一个 move_to 工具，放方块 20 次就成了 19 次，用通用大模型（不专门为机器人训练）通过外面一层 harness 直接控制机器人这条路一下火了，两个月冒出了几百个工作。这期按「机械臂的手往哪走，由谁来算」把它们分成三类：**直接控制**（大模型自己算坐标：Robocurve、RoboProbe、VIA、SOLVE、JustRUA、Embo-Harness、AMP1、Show-Harness，开源模型 ZAP、PEAR，以及 Auriga 的诊断实验）；**调技能**（大模型从菜单里挑技能、给 VLA 发指令：Gemini Robotics、Harness VLA、ForceHarness，以及「审 VLA」的银河通用和 Embo-Harness 对照）；**写程序**（大模型写一段代码去控机器人：Code as Policies、CaP-X、OpenRUA、COAP、RESET）。每一类先讲架构，再用同一个「把积木放进碗里」的例子一步步走一遍，每个代表工作一页讲清它和之前的做法差在哪；最后是三类对比、混着用（SEAR、X-Harness），以及怎么看 RoboDojo 榜单上的数字。

## 这期的材料从哪来

下表是 deck 里每个代表工作的论文（arXiv 链接，标题都核过）、项目页、官方博客和开源代码，每页数字的出处在 `notes/技术事实核查.md`。这些工作都是预印本、博客或第三方报告，没有一篇经过独立复现。deck 里的 20 段视频来自 Robocurve 的评测报告和各篇的项目页、官方博客，仓库里不放，视频页换成了片段的一帧。

| 类型 | 材料 | 链接 |
|---|---|---|
| 起源 · 第 2 页 | OpenAI：GPT-6 Astra 发布页 | <https://openai.com/index/gpt-6-astra> |
| 起源 · 第 2 页 | Robocurve CEO 的推文（2026-09-05） | <https://x.com/chooi_jeq/status/2096064315115839904> |
| 起源 · 第 2 页 | ARX 的推文（2026-09-06） | <https://x.com/ARXrobotics/status/2096328304794210604> |
| Robocurve · 第 3、12 页 | Robocurve：GPT-6 Astra on robot arms（评测报告，第 3、12 页的录像来自这里） | <https://openai.robocurve.org/gpt-6-astra/> |
| Robocurve · 代码 | robocurve/inspect-robots | <https://github.com/robocurve/inspect-robots> |
| 热潮 · 第 4 页 | Phillip Isola：Robot-Use Agents（博客，robot-use agent 这个说法的来源） | <https://web.mit.edu/phillipi/www/writing/robot-use-agents.html> |
| 热潮 · 第 4 页 | Awesome-Robot-Use-Agent（社区整理的列表） | <https://github.com/visitworld123/Awesome-Robot-Use-Agent> |
| 中间的桥 · 第 6 页 | Envisioning Agentic Robotics: A New Era of Robotic Systems | [arXiv:2611.18359](https://arxiv.org/abs/2611.18359) |
| 三种搭法 · 第 7 页 | SayCan: Do As I Can, Not As I Say（调技能这条线的起点） | [arXiv:2204.01691](https://arxiv.org/abs/2204.01691) |
| 直接控制 · 第 13 页 | RoboProbe: An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond | [arXiv:2609.24170](https://arxiv.org/abs/2609.24170) |
| 直接控制 · 代码 | RoboProbe/RoboProbe | <https://github.com/RoboProbe/RoboProbe> |
| 直接控制 · 第 14 页 | VIA: Visual Interface Agent for Robot Control | [arXiv:2607.11119](https://arxiv.org/abs/2607.11119) |
| 直接控制 · 第 14 页 | VIA 项目页（真机开台灯的视频来自这里） | <https://via.hengyuanhu.com/> |
| 直接控制 · 第 15 页 | SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator | [arXiv:2611.34750](https://arxiv.org/abs/2611.34750) |
| 直接控制 · 第 15 页 | SOLVE 项目页 | <https://serenos.github.io/solve-website/> |
| 直接控制 · 第 16 页 | JustRUA: A Controlled Study of GPT-6 Robot-Use Agents | [arXiv:2611.16009](https://arxiv.org/abs/2611.16009) |
| 直接控制 · 第 16 页 | JustRUA 项目页 / 代码 | <https://zefanw.github.io/JustRUA/> |
| 直接控制 · 第 17、33 页 | Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness | [arXiv:2611.31201](https://arxiv.org/abs/2611.31201) |
| 直接控制 · 第 17 页 | Embo-Harness 项目页 | <https://dravenalg.github.io/projects/Embo-Harness/> |
| 直接控制 · 第 18、34 页 | AMP1: On Agentic Manipulation Policies | [arXiv:2611.09892](https://arxiv.org/abs/2611.09892) |
| 直接控制 · 第 18 页 | AMP1 项目页 | <https://apple-aiml-research.github.io/ml-amp/> |
| 直接控制 · 第 19 页 | Show-Harness: Just a VLM Agent Can Play Robots | [arXiv:2609.10522](https://arxiv.org/abs/2609.10522) |
| 开源模型 · 第 21 页 | ZAP: Pretraining Knows What, Simulation Teaches How | [arXiv:2610.35817](https://arxiv.org/abs/2610.35817) |
| 开源模型 · 第 21 页 | ZAP 项目页 | <https://zero-real.github.io/> |
| 开源模型 · 第 22 页 | PEAR: Training Reasoning Models in Simulation to Natively Use Real Robots | [arXiv:2611.18562](https://arxiv.org/abs/2611.18562) |
| 开源模型 · 第 22 页 | PEAR 博客（真机录像和画画演示来自这里） | <https://mit-han-lab.github.io/pear-blog/> |
| 开源模型 · 代码 | mit-han-lab/pear | <https://github.com/mit-han-lab/pear> |
| 直接控制 · 第 23、24 页 | Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation | [arXiv:2611.01112](https://arxiv.org/abs/2611.01112) |
| 直接控制 · 第 23 页 | Auriga 项目页 | <https://auriga.stelledge.com/> |
| 调技能 · 第 28 页 | Gemini Robotics 1.5（技术报告） | [arXiv:2510.03342](https://arxiv.org/abs/2510.03342) |
| 调技能 · 第 28 页 | Google DeepMind 博客：Gemini Robotics 1.5（ER 演示片段来自这里） | <https://deepmind.google/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/> |
| 调技能 · 第 29 页 | Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents | [arXiv:2607.08448](https://arxiv.org/abs/2607.08448) |
| 调技能 · 第 29 页 | Harness VLA 项目页 | <https://harnessvla.github.io/> |
| 调技能 · 代码 | RLinf/RPent（Harness VLA 的代码） | <https://github.com/RLinf/RPent> |
| 调技能 · 第 30 页 | ForceHarness: Turning Force into Action and Physics for Frozen Frontier Models | [arXiv:2611.21099](https://arxiv.org/abs/2611.21099) |
| 调技能 · 第 32 页 | 银河通用：Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies | [arXiv:2609.38537](https://arxiv.org/abs/2609.38537) |
| 调技能 · 第 32 页 | 银河通用报告页（三栏对比视频来自这里） | <https://galaxygeneralrobotics.github.io/astra-policy/> |
| 写程序 · 第 38 页 | Code as Policies: Language Model Programs for Embodied Control | [arXiv:2209.07753](https://arxiv.org/abs/2209.07753) |
| 写程序 · 第 38 页 | Code as Policies 项目页 | <https://code-as-policies.github.io/> |
| 写程序 · 第 39 页 | CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation | [arXiv:2603.22435](https://arxiv.org/abs/2603.22435) |
| 写程序 · 第 39 页 | CaP-X 项目页 | <https://capgym.github.io/> |
| 写程序 · 第 40 页 | OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies | [arXiv:2610.02459](https://arxiv.org/abs/2610.02459) |
| 写程序 · 第 40 页 | OpenRUA 项目页 | <https://openrua.sh/> |
| 写程序 · 第 42 页 | COAP: Embodied Turing Machines: Stateful Code for Robot Recursive Self-Improvement | [arXiv:2610.12369](https://arxiv.org/abs/2610.12369) |
| 写程序 · 第 43 页 | RESET: One Demonstration, One Verified World, Self-Improved Skills Across Embodiments | [arXiv:2611.31894](https://arxiv.org/abs/2611.31894) |
| 写程序 · 第 43 页 | RESET 项目页 | <https://zainzh.github.io/RESET/> |
| 写程序 · 第 44 页 | URAI: Make Code as Policy Great Again | [arXiv:2609.39018](https://arxiv.org/abs/2609.39018) |
| 混着用 · 第 47 页 | SEAR: Self-Evolving Agentic Robotics | [arXiv:2610.18792](https://arxiv.org/abs/2610.18792) |
| 混着用 · 第 47 页 | SEAR 项目页 | <https://sear.bot/> |
| 混着用 · 第 44、48 页 | X-Harness: Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents | [arXiv:2611.34778](https://arxiv.org/abs/2611.34778) |
| 数字怎么看 · 第 49 页 | RoboDojo 榜单 | <https://robodojo-benchmark.com/> |
| 数字怎么看 · 第 49 页 | Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement | [arXiv:2611.08318](https://arxiv.org/abs/2611.08318) |
| 数字怎么看 · 第 49 页 | Anthropic：Claude Fable 5.2 发布页（RoboDojo 64.9 的出处） | <https://www.anthropic.com/claude-fable-and-mythos-5-2> |

## 笔记

- [`notes/技术事实核查.md`](notes/技术事实核查.md)：每页数字和说法的出处（论文标题、arXiv 号、表 / 节 / 图号），每条标「已核 / 推算 / 示意 / 未核实 / 只读了摘要」；对比图和三个「放积木」例子里的坐标、夹爪宽度、行号是示意。

## Slides

- [`slides/deck.html`](slides/deck.html)：视频里用的 PPT，HTML 格式，下载后用 Chrome 打开即可，方向键翻页（快捷键和每页讲什么见 [`slides/使用说明.md`](slides/使用说明.md)）
- [`slides/预览-全部页面.png`](slides/预览-全部页面.png)：全部页面缩略图，不想下载时先看这张

> 这期 deck 里有 20 段视频（第 3 页两段，第 12、14、15、16、17、18、21 页，第 22 页两段，第 28、29、30、32、38、39、40、43、47 页），仓库里不放视频文件，视频页换成了片段的一帧，原片链接见上表。工作页的第一张是「之前 vs 这篇」的对比示意图，按 `J` 依次换成论文原图和视频那一帧；分步页的页码见 `slides/使用说明.md`。
