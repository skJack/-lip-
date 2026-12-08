# 第 58 期 · 灵巧手（一）

**视频标题**：灵巧手（一）：结构与抓取

灵巧手系列第一期。先讲手：人手和手指、手掌手腕的结构，灵巧手的几种造法（直驱、腱绳、连杆、欠驱动、气动液压），手上的传感器，论文里用得最多的几只手和价格，以及 Sharpa Wave 和这两年的新手各属于哪一类。再讲静止抓取：怎么判断抓得牢（力封闭），DexGraspNet 怎么不靠人示范、靠物理规则批量造出 132 万条抓取，然后是边看边抓的生成模型（DexGraspNet 2.0）、师生蒸馏（UniDexGrasp）、DextrAH-G、换一只手（D(R,O)）和 2026 年的新工作。

## 这期的材料从哪来

下表是 deck 里用到的论文（arXiv 链接）、官方视频和项目页，每页数字的出处在 `notes/技术事实核查.md`。deck 里的视频来自各公司官方视频和各论文项目页，仓库里不放，视频页换成了片段的一帧；手的渲染图是用 MuJoCo Menagerie 公开模型自己渲染的。

| 类型 | 材料 | 链接 |
|---|---|---|
| 为什么要灵巧手 · 第 3 页 | UMI: Universal Manipulation Interface（项目页，夹爪抓杯子的视频来自这里） | <https://umi-gripper.github.io/> |
| 为什么要灵巧手 · 第 3 页 | Google DeepMind：Gemini Robotics Demo: Lunch Packing with ALOHA 2 | <https://www.youtube.com/watch?v=m-G4-slYcGE> |
| 为什么要灵巧手 · 第 3 页 | RoboPSer（转笔） | [arXiv:2611.41908](https://arxiv.org/abs/2611.41908) |
| 为什么要灵巧手 · 第 3 页 | Twisting Lids Off with Two Hands | [arXiv:2403.02338](https://arxiv.org/abs/2403.02338) |
| 为什么要灵巧手 · 第 3 页 | Twisting Lids Off with Two Hands（项目页视频） | <https://www.youtube.com/watch?v=TaRva6UjrCo> |
| 捆着动 · 第 5 页 | Adaptive Synergies for the Design and Control of the Pisa/IIT SoftHand（IJRR 视频） | <https://www.youtube.com/watch?v=lIqzHO1TPOU> |
| 手 · 第 10–15 页 | LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning | [arXiv:2309.06440](https://arxiv.org/abs/2309.06440) |
| 手 · 第 12 页 | Aero Hand Open | [arXiv:2608.28578](https://arxiv.org/abs/2608.28578) |
| 手 · 第 13 页 | 因时机器人：仿人五指灵巧手产品介绍（B 站） | <https://www.bilibili.com/video/av113434767131001> |
| 手 · 第 13 页 | Munro Live：Inside the Inspire RH56DFQ Robotic Hand · Complete Teardown（第三方拆解） | <https://www.youtube.com/watch?v=nhOiGu9qqzY> |
| 手 · 第 14 页 | ReSkin: versatile, replaceable, lasting tactile skins | [arXiv:2111.00071](https://arxiv.org/abs/2111.00071) |
| 手 · 第 15 页 | Learning Dexterous Manipulation: Hands, Simulators, Training, and Evaluation（综述，论文里用什么手的统计） | [arXiv:2610.33486](https://arxiv.org/abs/2610.33486) |
| 手 · 第 11、16、18 页 | Boston Dynamics：New Hands for Atlas | <https://www.youtube.com/watch?v=4whgw2gLBS8> |
| 手 · 第 12、16、18 页 | 1X：NEO's Hands | <https://www.youtube.com/watch?v=QRyXV3csReA> |
| Sharpa Wave · 第 17 页 | SharpaWave 产品片 | <https://www.youtube.com/watch?v=GcTUlOHvdOs> |
| Sharpa Wave · 第 17 页 | Bimanual Robotic Dexterity: Apple Peeling Demo with Sharpa Wave | <https://www.youtube.com/watch?v=UVQdqf8ppuw> |
| 新手 · 第 18 页 | Ruka-v2（对比表里把 Sharpa Wave、Wuji 记为直驱） | [arXiv:2603.26660](https://arxiv.org/abs/2603.26660) |
| 新手 · 第 18 页 | Unitree Dex5-S 官方视频 | <https://www.youtube.com/watch?v=LAT2RIKjhTo> |
| 新手 · 第 18 页 | WUJI HAND 官方发布视频 | <https://www.youtube.com/watch?v=LXVV-oErD8s> |
| 新手 · 第 18 页 | ROBOTERA XHAND 1 Pro 官方视频 | <https://www.youtube.com/watch?v=lvkAYDTsHOw> |
| 新手 · 第 18 页 | Introducing the new Allegro Hand V6 | <https://www.youtube.com/watch?v=Zu9CXUPhoSY> |
| 新手 · 第 18 页 | Optimus - Gen 2 · Tesla | <https://www.youtube.com/watch?v=cpraXaw7dyc> |
| 新手 · 第 18 页 | Figure 03 官方视频 | <https://www.youtube.com/watch?v=Eu5mYMavctM> |
| 新手 · 第 18 页 | Shadow DEX-EE Series Technical Specifications（腱绳驱动的出处） | <https://shadowrobot.com/wp-content/uploads/2026/05/Shadow-DEX-EE-Series-Technical-Specifications.pdf> |
| 抓取 · 第 22–24 页 | DFC: Synthesizing Diverse and Physically Stable Grasps with Arbitrary Hand Structures | [arXiv:2104.09194](https://arxiv.org/abs/2104.09194) |
| 抓取 · 第 24–28 页 | DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset | [arXiv:2210.02697](https://arxiv.org/abs/2210.02697) |
| 抓取 · 第 24–28 页 | DexGraspNet 项目页 / 代码 | <https://pku-epic.github.io/DexGraspNet/> |
| 抓取 · 第 30 页 | DexGraspNet 2.0 | [arXiv:2410.23004](https://arxiv.org/abs/2410.23004) |
| 抓取 · 第 30 页 | DexGraspNet 2.0 项目页（真机视频来自这里） | <https://pku-epic.github.io/DexGraspNet2.0/> |
| 抓取 · 第 31 页 | UniDexGrasp | [arXiv:2303.00938](https://arxiv.org/abs/2303.00938) |
| 抓取 · 第 31 页 | UniDexGrasp++ | [arXiv:2304.00464](https://arxiv.org/abs/2304.00464) |
| 抓取 · 第 32 页 | DextrAH-G | [arXiv:2407.02274](https://arxiv.org/abs/2407.02274) |
| 抓取 · 第 32 页 | DextrAH-G 1x 视频 | <https://www.youtube.com/watch?v=6shKXJE4qpY> |
| 抓取 · 第 32 页 | DextrAH-RGB | [arXiv:2412.01791](https://arxiv.org/abs/2412.01791) |
| 抓取 · 第 33 页 | D(R,O) Grasp | [arXiv:2410.01702](https://arxiv.org/abs/2410.01702) |
| 抓取 · 第 34–35 页 | ClutterDexGrasp | [arXiv:2506.14317](https://arxiv.org/abs/2506.14317) |
| 抓取 · 第 34–35 页 | DexVLG | [arXiv:2507.02747](https://arxiv.org/abs/2507.02747) |
| 抓取 · 第 35 页 | DexFormer 2.0 | [arXiv:2611.20273](https://arxiv.org/abs/2611.20273) |
| 抓取 · 第 35 页 | OpenDexGrasp | [arXiv:2609.18117](https://arxiv.org/abs/2609.18117) |
| 抓取 · 第 35 页 | T(R,O) Grasp++ | [arXiv:2610.25410](https://arxiv.org/abs/2610.25410) |

## 笔记

- [`notes/技术事实核查.md`](notes/技术事实核查.md)：第 1–35 页每页数字和说法的出处，每条标「已核 / 转引 / 推算 / 示意 / 判断 / 未核实」；标「示意」的是编的算例。

## Slides

- [`slides/deck.html`](slides/deck.html)：视频里用的 PPT，HTML 格式，下载后用 Chrome 打开即可，方向键翻页（快捷键和每页讲什么见 [`slides/使用说明.md`](slides/使用说明.md)）
- [`slides/预览-全部页面.png`](slides/预览-全部页面.png)：全部页面缩略图，不想下载时先看这张

> 这期视频页仓库里不放视频文件，换成了片段的一帧，原片链接见上表。分步页按 `J` 走一步，页码见 `slides/使用说明.md`。手内操作（转东西、转笔）留到后面的视频，这里只放到第 35 页。
