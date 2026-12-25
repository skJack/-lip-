# 可lip · Slides 与论文笔记

这是我在抖音 / B站 / 小红书 / 视频号上「可lip」账号讲论文的视频的配套资料：每期视频里用的 PPT（HTML 版，可下载本地翻页）和我读对应论文时写的整理笔记。目前六个系列，外加「模型拆解」（每期独立）：

- **跟着 H3 学视频生成**（第 16 期，拆成四个视频）：拿 MiniMax 2026 年 8 月开源的音画一体视频模型 H3（海螺 3.0）当例子，一期拆它一个模块，顺便把视频生成的知识点讲清楚：Flow Matching 训练方法 → 信息流（四种输入拼成一条序列）→ AdaLN → 位置编码。H3 没有论文，讲的都来自它的开源代码
- **VLA 入门**（第 21–24 期）：机器人大模型 VLA（Vision-Language-Action），按 Physical Intelligence 的 π 系列时间线走：RT-2 → OpenVLA → π0 → π0.5 → π*0.6 → π0.7
- **世界模型**（第 27 期起）：第一期从 2018 年的 World Models 讲到 DayDreamer（在模型的梦里训策略）；第二期讲 LeCun 的 JEPA 这条线（不生成像素、在表征空间预测），从 2022 年立场文讲到 V-JEPA 2 真机抓放；第三期讲拿视频生成模型当世界模型这条线，UniPi、Genie 做背景，重点是 NVIDIA 的 Cosmos Policy 和 Cosmos 3，看动作怎么一步步从模型外面走进模型里面
- **模型拆解**（每期独立）：第 30 期讲 TypeSafe 的 Jev——一个不生成文本、只返回校准概率的决策模型。它没有论文也没有权重，资料是官方文档 + 社区一万次 API 探针的逆向 + 九份独立评测；第 63 期拆 Physical Intelligence 的 π1——动作从预训练第一天就进来的 VLA，按架构 → 训练 → 数据 → 推理 → 拿官网回放走一遍 → 结果的顺序讲，重点是一次预训练、预测未来画面、两层推理和靠标签分层；第 66 期拆亚马逊的 Ora——没有动作专家，机器人的动作就是大模型词表里的 4,096 个 token，按架构 → 训练 → 推理 → 数据 → 走一遍 → 结果的顺序讲，权重是开源的，所以多了一块自己跑的测试
- **具身智能基础**（第 32 期起）：第一期讲仿真到底在算什么——从一个小球落地讲 MuJoCo 每 2 毫秒算的碰撞、受力、积分，拆开 LIBERO 怎么出题、怎么判，再让 π0.5 在 LIBERO 里完整跑一局（抓空、重抓、放好），最后看 LIBERO-PRO、RoboTwin 2.0、RoboCasa365、BEHAVIOR、RoboLab 这些新 benchmark 换了哪一层，例子全是自己跑的；第二期讲数据集——从本体、观测、动作、示教这些基础概念讲起，把 BridgeData、DROID、OXE、AgiBot World、RoboMIND、RH20T、2026 年的五个新真机数据、robomimic、LIBERO、CALVIN、MimicGen、RoboCasa365、RoboTwin 2.0，到 Ego4D、EgoDex 这些人类数据过一遍，每个说清本体、采集方式、数据类型、规模、场景和开放下载情况；**30 个数据集的论文 / 项目 / 下载 / 许可链接都在那期的 README 里**；第三期（第 35 期「机器人大揭秘」）讲本体——单臂、手、双臂、四足、人形五类里最常出镜的 12 台（Franka、UR5e、SO-101、Shadow、Sharpa、ALOHA、智元精灵、Spot、Go2、G1、Atlas、Optimus、Figure 03）外加每类几台粗讲，每台讲清楚谁家做的、基本参数、能干什么、值多少钱；第四期（第 39 期）讲 VLN 视觉语言导航——机器人听一句话、自己走到地方：从第一个考场 R2R 讲起，按三条路线（专门训导航模型 → 大模型当大脑 → 导航 VLA，NaVid 详讲）走到 2026 年千问、高德、Mistral 下场，最后是 NavGPT-3 在 RxR-CE 上第一次追平人类
- **具身智能中的强化学习**（第 41 期起）：讲强化学习在具身智能里怎么用，原计划三期、现在拆成四期：仿真里练 → VLA 的 R1 时刻 → 上真机 → 世界模型里练（2026-11 把上真机挪到了第三期）。第一期「仿真里练」拆成上下两集：上集把强化学习从零讲清楚（PPO 训练全景和五步），再沿 ETH 四足这条线讲机器狗怎么在仿真里练完直接上真机（Hwangbo 2019 照开源代码详讲、Lee 2020、legged_gym）；下集讲人形机器人怎么照着人学跳舞翻跟头（DeepMimic 范式 → BeyondMimic → SONIC），重点是 SuperMimic：学一个可求导的世界模型、在想象里练，一张卡 3 小时超过 128 张卡 7 天。第二期「VLA 的 R1 时刻」讲一个只会模仿的 VLA 怎么用强化学习接着练：先补 GRPO（DeepSeek-R1 用的那个），再按动作头分三种练法——token 头直接练（SimpleVLA-RL、RL4VLA）、flow 头往去噪里加噪声（πRL）、大模型一个参数不改只挑起点的噪声（DSRL）。第三期「上真机」讲 VLA 怎么直接在真的机器人上练：先补 off-policy（数据反复用、Q 和 TD、改策略的三种办法）和前传 HIL-SERL，再讲三篇——RECAP（π*0.6，改整个模型、把好坏写成一句话照监督学）、GR-RL（先删示范里的失误，再冻住大模型在线挑噪声）、RL Token（π0.6 一个参数不改，只在最难那几秒练一个小 actor-critic）
- **真机部署方法总结**（第 50 期，上下两集）：把 VLA 上真机时现在真在用的 trick 按「部署时就能改」和「训练前和数据侧」分两集讲完，每招讲出自哪篇、怎么做、现在谁在用。上集 19 招：边做边想（异步推理、RTC、训练时 RTC、VLASH、A2C2、FASTER，RTC 上真机怎么调）、算得快（推理放在有线局域网的 GPU 上、realtime-vla、编译和量化、少走几步去噪）、送到电机（阻抗、插值升频、速度前馈、比示范跑得快）；下集 13 招：动作怎么写（相对动作、分位数归一化、夹爪单独处理、滑窗平均）、模型看什么（少喂本体状态、腕部广角相机、部署时修图 BYOVLA）、整理数据（延迟匹配、去静止帧、什么样的示范算好、CUPID）、偏了怎么补（HG-DAgger、RaC、CR-DAgger）

| 期 | 系列 | 视频标题 | 讲的论文 | 目录 |
|---|---|---|---|---|
| 第 16 期 | 跟着 H3 学视频生成（一） | 跟着 H3 学视频生成①：Flow Matching，所有视频模型的训练方法 | Flow Matching、Rectified Flow（H3 本身没有论文） | [`10-第16期-跟着H3学视频生成(一)-FlowMatching/`](10-第16期-跟着H3学视频生成(一)-FlowMatching/) |
| 第 16 期 | 跟着 H3 学视频生成（二） | 跟着H3学视频生成②：不架桥了，39230行拼成一条序列 | 无论文（H3 开源代码，对照 Wan2.2） | [`11-第16期-跟着H3学视频生成(二)-信息流/`](11-第16期-跟着H3学视频生成(二)-信息流/) |
| 第 16 期 | 跟着 H3 学视频生成（三） | 跟着H3学视频生成③：33B的模型，推理时只装19.3B | DiT 的 adaLN-Zero（H3 开源代码） | [`12-第16期-跟着H3学视频生成(三)-AdaLN/`](12-第16期-跟着H3学视频生成(三)-AdaLN/) |
| 第 16 期 | 跟着 H3 学视频生成（四） | 跟着H3学视频生成④：音画同步没有专门模块，全靠位置编码 | RoPE / RoFormer（H3 开源代码） | [`13-第16期-跟着H3学视频生成(四)-位置编码/`](13-第16期-跟着H3学视频生成(四)-位置编码/) |
| 第 21 期 | VLA 入门（一） | 机器人大模型 VLA 入门：从 Google 的 RT-2 到 Physical Intelligence 的 π0，三篇论文讲清动作是怎么输出的 | RT-2、OpenVLA、π0（前置：SayCan） | [`01-第21期-VLA入门(一)-RT-2-OpenVLA-π0/`](01-第21期-VLA入门(一)-RT-2-OpenVLA-π0/) |
| 第 22 期 | VLA 入门（二） | π0.5：机器人怎么进没见过的家干活｜VLA 入门 | π0.5（前置：π0-FAST、Hi Robot） | [`02-第22期-VLA入门(二)-π0.5/`](02-第22期-VLA入门(二)-π0.5/) |
| 第 23 期 | VLA 入门（三） | π*0.6 强化学习：让机器人越练越强 | π*0.6 (RECAP) | [`03-第23期-VLA入门(三)-πstar0.6-RECAP强化学习/`](03-第23期-VLA入门(三)-πstar0.6-RECAP强化学习/) |
| 第 24 期 | VLA 入门（四） | π0.7 论文讲清楚：一个通用机器人模型不做微调，直接叠衣服、做咖啡、进没见过的厨房 | π0.7（前置：MEM、RTC） | [`04-第24期-VLA入门(四)-π0.7/`](04-第24期-VLA入门(四)-π0.7/) |
| 第 27 期 | 世界模型（一） | 世界模型第1期 · 梦的开始：从 World Models 到 DayDreamer，让策略在梦里练，机器狗真机 1 小时学会走路 | World-Models、DayDreamer、PlaNet、Dreamer-v1、Dreamer-v2、Dreamer-v3 | [`05-第27期-世界模型(一)-梦的开始-WorldModels-Dreamer-DayDreamer/`](05-第27期-世界模型(一)-梦的开始-WorldModels-Dreamer-DayDreamer/) |
| 第 28 期 | 世界模型（二） | 世界模型第2期 · JEPA：不生成像素，在表征空间预测未来｜从 LeCun 立场文到 V-JEPA 2 真机零样本抓放 | LeCun-2022-立场文、V-JEPA-2、V-JEPA、DINO-WM（前置：VLA-JEPA、LeWorldModel） | [`06-第28期-世界模型(二)-JEPA-LeCun立场文-IJEPA-VJEPA-DINOWM-VJEPA2/`](06-第28期-世界模型(二)-JEPA-LeCun立场文-IJEPA-VJEPA-DINOWM-VJEPA2/) |
| 第 29 期 | 世界模型（三） | 世界模型第3期 · Cosmos：视频生成模型怎么变成机器人策略｜从 UniPi、Genie 到 NVIDIA 的 Cosmos Policy 和 Cosmos 3 | Cosmos-Policy、Cosmos-3、UniPi、Genie、Cosmos-1（前置：Cosmos-Predict2.5） | [`07-第29期-世界模型(三)-Cosmos-UniPi-Genie-CosmosPolicy-Cosmos3/`](07-第29期-世界模型(三)-Cosmos-UniPi-Genie-CosmosPolicy-Cosmos3/) |
| 第 30 期 | 模型拆解 | Jev：一个字都不写的模型，一周拿下 HN 近两千分——结构、RLCD 训练、100% 合成数据，和我接进 PaperDance 的实测 | 无论文（官方文档 + 社区逆向 + 独立评测） | [`08-第30期-Jev-不生成文本的决策模型/`](08-第30期-Jev-不生成文本的决策模型/) |
| 第 31 期 | 世界模型（四） | 世界模型第4期 · World Action Model：视频预测到底怎么帮到动作｜从 UniPi、GR-1、VPP、UWM 到 NVIDIA DreamZero 和蚂蚁 LingBot-VA | DreamZero、LingBot-VA、UniPi、GR-1、VPP、UWM（前置：Fast-WAM、WM-to-WAM-教程） | [`09-第31期-世界模型(四)-WorldActionModel-DreamZero-LingBotVA/`](09-第31期-世界模型(四)-WorldActionModel-DreamZero-LingBotVA/) |
| 第 32 期 | 具身智能基础（一） | 具身智能仿真，一次讲清楚：从 MuJoCo、LIBERO 到 π0.5 实战 | MuJoCo、LIBERO、π0.5（自己跑）；新 benchmark：LIBERO-PRO、RoboTwin 2.0、RoboCasa365、BEHAVIOR、RoboLab | [`14-第32期-具身智能仿真-MuJoCo-LIBERO-π0.5/`](14-第32期-具身智能仿真-MuJoCo-LIBERO-π0.5/) |
| 第 33 期 | 具身智能基础（二） | 具身智能数据集，一次讲清楚：从 DROID、OXE 到 AgiBot、LIBERO | 无主讲论文；30 个数据集：BridgeData V2、DROID、OXE、UMI、AgiBot World、RoboMIND、RH20T、MolmoAct2、HABIT、ABC-130K、robomimic、LIBERO、CALVIN、MimicGen、RoboCasa365、RoboTwin 2.0、Ego4D、EgoDex、R2R、HM3D 等（链接全在这期的 README） | [`15-第33期-具身智能的数据集-DROID-OXE-AgiBot-LIBERO/`](15-第33期-具身智能的数据集-DROID-OXE-AgiBot-LIBERO/) |
| 第 35 期 | 具身智能基础（三） | 机器人大揭秘 | 无论文；Franka、UR5e、SO-101、Shadow、Sharpa、ALOHA、智元精灵、Spot、Go2、G1、Atlas、Optimus、Figure 03 | [`16-第35期-机器人大揭秘-Franka-ALOHA-Spot-宇树-Atlas/`](16-第35期-机器人大揭秘-Franka-ALOHA-Spot-宇树-Atlas/) |
| 第 39 期 | 具身智能基础（四） | VLN 视觉语言导航：听一句话，在没来过的房子里自己走到地方 | R2R、Speaker-Follower、VLN-CE、NavGPT、NaVid、Uni-NaVid、StreamVLN、DualVLN、千问 Qwen-RobotNav、高德 ABot-N0 / N1、Mistral Robostral Navigate、NavGPT-3 | [`17-第39期-VLN视觉语言导航-R2R-NaVid-千问-高德-Mistral/`](17-第39期-VLN视觉语言导航-R2R-NaVid-千问-高德-Mistral/) |
| 第 41 期 | 具身智能中的强化学习（一 · 上集） | 强化学习从零讲清楚：机器狗在仿真里练完，直接上真机（上） | PPO、Hwangbo 2019（执行器网络）、Lee 2020（师生蒸馏）、legged_gym | [`18-第41期-具身强化学习(一)上集-PPO-ETH四足-Hwangbo2019-legged_gym/`](18-第41期-具身强化学习(一)上集-PPO-ETH四足-Hwangbo2019-legged_gym/) |
| 第 41 期 | 具身智能中的强化学习（一 · 下集） | SuperMimic：一张卡练 3 小时，超过英伟达 128 张卡练 7 天（下） | DeepMimic、BeyondMimic、GMT、TWIST、SONIC、SuperMimic | [`19-第41期-具身强化学习(一)下集-DeepMimic-BeyondMimic-SONIC-SuperMimic/`](19-第41期-具身强化学习(一)下集-DeepMimic-BeyondMimic-SONIC-SuperMimic/) |
| 第 41 期 | 具身智能中的强化学习（二） | VLA 中的强化学习 | GRPO（DeepSeekMath / DeepSeek-R1）、SimpleVLA-RL、RL4VLA、πRL、DSRL | [`20-第41期-具身强化学习(二)-VLA的R1时刻-SimpleVLA-RL-RL4VLA-πRL-DSRL/`](20-第41期-具身强化学习(二)-VLA的R1时刻-SimpleVLA-RL-RL4VLA-πRL-DSRL/) |
| 第 41 期 | 具身智能中的强化学习（三） | 上真机：VLA 在真的机器人上，怎么用强化学习接着练 | RECAP（π*0.6）、GR-RL、RL Token（前传：QT-Opt、HIL-SERL） | [`21-第41期-具身强化学习(三)-上真机-RECAP-GR-RL-RL-Token/`](21-第41期-具身强化学习(三)-上真机-RECAP-GR-RL-RL-Token/) |
| 第 50 期 | 真机部署方法总结（上） | 真机部署方法总结（上） | RTC、训练时 RTC、VLASH、A2C2、realtime-vla、阻抗和插值（Dream Machines 调参） | [`22-第50期-真机部署方法总结(上)-部署时就能改-RTC-VLASH-realtime-vla-阻抗/`](22-第50期-真机部署方法总结(上)-部署时就能改-RTC-VLASH-realtime-vla-阻抗/) |
| 第 50 期 | 真机部署方法总结（下） | 真机部署方法总结（下） | UMI、State-free、BYOVLA、CUPID、HG-DAgger、RaC、CR-DAgger（外加好示范的八条标准） | [`23-第50期-真机部署方法总结(下)-训练前与数据侧-相对动作-State-free-UMI-DAgger/`](23-第50期-真机部署方法总结(下)-训练前与数据侧-相对动作-State-free-UMI-DAgger/) |
| 第 53 期 | Robotic Agent 详解 | Robotic Agent 详解：大模型怎么控制机器人 | RoboProbe、SOLVE、PEAR、Harness VLA、ForceHarness、OpenRUA、COAP 等 25 篇 | [`24-第53期-Robotic-Agent详解-直接控制-调技能-写程序/`](24-第53期-Robotic-Agent详解-直接控制-调技能-写程序/) |
| 第 58 期 | 灵巧手（一） | 灵巧手（一）：结构与抓取 | DexGraspNet、DexGraspNet 2.0、UniDexGrasp、DextrAH-G、D(R,O) Grasp 等 | [`25-第58期-灵巧手(一)-结构与抓取-直驱腱绳连杆-DexGraspNet/`](25-第58期-灵巧手(一)-结构与抓取-直驱腱绳连杆-DexGraspNet/) |
| 第 63 期 | 模型拆解 | π1 全拆解：原生训练的 VLA，能独立干将近 7 分钟的活 | π1 技术报告（前作：π0.7、MEM、EgoLAP 等） | [`26-第63期-π1全拆解-原生训练的VLA-两层推理/`](26-第63期-π1全拆解-原生训练的VLA-两层推理/) |
| 第 66 期 | 模型拆解 | 亚马逊 Ora 全拆解：打不过大模型，就加入大模型 | Ora 官网 + 开源代码和权重（没有论文） | [`27-第66期-Ora全拆解-机器人动作变成大模型的token/`](27-第66期-Ora全拆解-机器人动作变成大模型的token/) |

## 目录结构

每期一个文件夹，编号就是视频期数，里面固定两个子目录：

```
NN-第NN期-系列名(x)-论文名/
├── README.md            这期讲了什么、涉及哪些论文（带 arXiv 链接）
├── slides/
│   ├── deck.html        视频里用的 PPT，Chrome 打开，方向键翻页
│   ├── media/           PPT 用到的图
│   ├── 使用说明.md       快捷键 + 每一页对应讲什么
│   └── 预览-全部页面.png  全部页面缩略图
└── notes/
    └── <论文名>-调研笔记.md   固定 6 段：要解决的问题 / 方法 / 实验 / 局限 / 复现要点 / 关键引用链
```

## 怎么看 Slides

1. 点右上角 **Code → Download ZIP**（或 `git clone`），解压
2. 用 Chrome 打开某一期的 `slides/deck.html`
3. `→` / 空格下一页，`←` 上一页，`F` 全屏，左上角 `☰` 展开页面列表；`deck.html#10` 直接跳第 10 页

第 16 期（H3 四期）的 deck 比其他系列早，按键不一样：画布 1280×720，`→` / 空格 / 单击会先把本页的动画一个个放出来、放完才翻页，`←` 回退，`Home` / `End` 首尾页；没有 `F`、`☰` 和 `#10` 这种跳页（第三、四期左上角有一排页码按钮，鼠标移过去才显出来）。这四份 deck 的图全是 SVG / Canvas 现画的，没有图片文件。

第 30 期的 4 页视频也不在仓库里（3 页 TypeSafe 官方 demo、1 页我自己产品的前后对比），那几页换成了截图。第 24 期的 6 页演示视频不在仓库里，`deck.html` 从 Physical Intelligence 官网直接加载，看那几页需要联网。第 27 期的视频（World Models 官网的演示片段、DayDreamer 的官方视频）体积不大，直接放在 `slides/media/video/` 里，离线可看。第 28 期和第 29 期没有视频，各有一页键盘控制的分步动画（第 28 期第 16 页、第 29 期第 22 页，`J` 下一步、`K` 上一步）。第 32 期的 3 段视频（小球落地、步长对比、π0.5 一局的高清回放）是我们自己用 MuJoCo 渲染的，放在 `slides/media/` 里，离线可看。第 33 期的 13 段视频是各数据集官方项目页上的原视频，`deck.html` 在线加载，看那几页需要联网（封面帧在仓库里，离线能看到第一帧）。第 35 期的 35 段演示视频是从各公司和项目的官方视频里切的，仓库里不放，视频页换成了第一帧，原片链接在那期的 README。第 39 期的 12 段演示视频同样不放，视频页换成了片段的一帧，原片链接在那期的 README；那期第 6 页是分步动画（`G` / `J` 下一步、`K` 上一步）。第 41 期上集没有视频页；下集的 6 段 SuperMimic 官方片子不放，视频页换成了片段的一帧，原片在 SuperMimic 项目页；两集都有几页分步动画（`G` / `J` 下一步、`K` 上一步，页码见各集的 `使用说明.md`）。第 41 期第二期的 4 段视频（RL Token 插网线、DSRL 开烤面包机）也不放，视频页换成了片段的一帧，原片在两个项目页，链接在那期的 README；分步页同样按 `G` / `J`、`K` 走。第 41 期第三期的 14 段视频（π*0.6 做咖啡、GR-RL 穿鞋带、RL Token 拧螺丝和训练过程等）同样不放，视频页换成了片段的一帧，原片在 Physical Intelligence、字节跳动 Seed 和 HIL-SERL 的官方页面，链接在那期的 README。第 50 期上集的 6 段视频（Physical Intelligence 的 RTC 研究页、VLASH 官方 demo）和下集的 7 段视频（State-free Policy、BYOVLA、UMI、RaC、CR-DAgger 的项目页和 DAgger 作者的马里奥对比视频）同样不放，视频页换成了片段的一帧，原片链接在各集的 README；两集都有很多分步页（`G` / `J` 下一步、`K` 上一步，页码见各集的 `使用说明.md`）。第 66 期 Ora 官网的 11 段演示同样不放，换成了片段的一帧，原片在 Ora 官网；自己录的 5 段试玩和自己跑的 2 局仿真在 `slides/media/` 里，离线可看。

## 关于笔记和图片

- 第 30 期没有论文笔记，只有一份「技术事实核查」：视频里每个数字的出处，标明哪些是厂商自己公布的、哪些是第三方测的、哪些是我的推断。
- 第 32 期也没有论文笔记：`notes/` 里一份「技术事实核查」（每个数字是自己跑出来的、读代码看到的，还是引用论文和排行榜的），一份「benchmark 数字核查」（新 benchmark 的分数逐条回原文核对的明细，带论文版本、表号和排行榜链接）。
- 第 33 期（数据集）也没有论文笔记：`notes/` 里是六份整理——数据集基本情况速查、使用现状与开放状态（许可、访问条件、榜上成绩）、2026 新真机数据核对、OXE 子集与 OpenVLA 配方、发表信息、技术事实核查；30 个数据集的论文 / 项目 / 下载 / 许可链接汇总在那期的 README。
- 第 35 期（机器人本体）也没有论文笔记：`notes/` 里一份「技术事实核查」，公司背景和每页数字的出处，标了已核 / 媒体 / 口径。
- 第 39 期（VLN）讲到的论文很多，但没有单独的论文笔记：`notes/` 里一份「技术事实核查」，每页数字对应的论文表号、图号、章节，还有各模型预训练底座的对照表；论文的 arXiv 链接列在那期的 README。
- 第 41 期（具身智能中的强化学习）也没有单篇的论文笔记：上下集、第二期和第三期的 `notes/` 各一份「技术事实核查」，每页数字的出处（论文章节、表号、图号、开源代码），下集末尾附了沿用页的出处；论文的 arXiv 链接、代码和相关视频列在各集的 README。
- 第 50 期（真机部署方法总结）也没有单篇的论文笔记：上下两集的 `notes/` 各一份「技术事实核查」，每页数字的出处（论文章节、表号、图号、开源代码行号），下集还写了每招「谁在用」等级是按哪些公开资料判断的；下集第 8 页「滑窗平均」出自比赛冠军队的直播分享，核查里是转述。论文、项目页和代码的链接列在各集的 README。
- 第 66 期（Ora）没有论文可做笔记：`notes/` 里一份「技术事实核查」，每页数字的出处（官网正文和脚注、真机日志、开源代码、第三方榜单），自己下权重跑出来的数标了「自测」。
- 第 16 期（H3 四期）也没有论文笔记：H3 没发论文，每期的 `notes/` 是一份「技术事实核查」——H3 的数字来自官方开源代码、权重配置和我自己的推理实测，通用知识（Flow Matching、AdaLN、RoPE）标了论文出处。
- 笔记是我自己读论文的整理，数字来自论文正文和图表；PI 的结果图很多是没有数值的柱状图，笔记里标「估读」的数是从图上估的，视频里我都说的「左右」。
- PPT 里的论文插图版权归各论文作者（Google DeepMind、Stanford、Physical Intelligence、UC Berkeley、MIT、NVIDIA 等），第 30 期里的产品截图和图表版权归 TypeSafe AI 及各报道方，第 32 期第 36 页的 benchmark 缩略图取自各论文首图和项目页，第 33 期的 13 张视频封面帧取自各数据集官方视频，第 35 期的视频封面帧和静帧取自各公司官方视频（Boston Dynamics、Tesla、Figure、宇树、智元、1X 等），第 39 期的论文插图版权归各论文作者、视频页的静帧取自各项目页和官方视频（NaVILA、NaVid、DualVLN、千问、高德、Mistral 等），第 41 期的论文插图版权归各论文作者（ETH Zurich、UC Berkeley、NVIDIA、Stanford、OpenAI 等）、下集视频页的静帧取自 SuperMimic 官方片子，第二期的论文插图版权归各论文作者（DeepSeek、清华、上海 AI Lab、UC Berkeley、华盛顿大学等）、视频页的静帧取自 Physical Intelligence 的 RL Token 项目页和 DSRL 项目页，第三期的论文插图版权归各论文作者（Physical Intelligence、字节跳动 Seed、Google、UC Berkeley 等）、视频页的静帧取自 π*0.6 博客、RL Token 研究页、GR-RL 项目页和中文博客、HIL-SERL 项目页，第 50 期的论文插图版权归各论文作者（Physical Intelligence、MIT、Stanford、Princeton、Google DeepMind、智元等）、视频页的静帧取自 Physical Intelligence 的 RTC 研究页、VLASH 官方 demo 和各论文项目页，第 66 期的演示画面和交互图取自 Ora 官网、版权归 Amazon FAR、UC Berkeley、CMU；来源在各期的 `使用说明.md` 和 `notes/` 里都有标注；本仓库只用于学习交流。
- 论文原文请去 arXiv 看，仓库里不放 PDF。

视频在各平台搜「可lip」。有问题欢迎开 issue 或在视频评论区留言。
