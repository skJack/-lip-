# 第 66 期 · 模型拆解

**视频标题**：亚马逊 Ora 全拆解：打不过大模型，就加入大模型

拆亚马逊 FAR、伯克利和 CMU 2026-12-15 发布的 Ora，按架构 → 训练 → 推理 → 数据 → 走一遍 → 结果的顺序走。Ora 没有动作专家：拿 Qwen3.5-9B 接着训，在词表里加 4,096 个动作 token，思考的文字和动作写在同一条序列里，一整局就是一段长上下文。六分之一秒的双臂动作压成 5 个 token，每秒做 6 次决定；KV cache 留思考的文字和当时的画面，hidden state 记住一路读过的东西。训练分三步：模仿学习（预测下一个 token）→ Agentic DAgger（大模型只用语言纠正）→ 强化学习。权重和推理代码是开源的，所以这期我把它下下来跑了一遍：把官方的真机记录逐步回放、在仿真里自己跑了几局，第 10、12、24–26、33 页都有自己量的数。最后是结果和要打的折扣：官方没给真机成功率、没有消融，技术报告和训练代码还没放。

## 这期的材料从哪来

Ora 还没有论文，技术报告官网写着 Coming soon。下表是官网、开源仓库、权重、第三方榜单，和 deck 里讲到的论文（arXiv 链接）；每页数字的出处在 `notes/技术事实核查.md`。

| 类型 | 材料 | 链接 |
|---|---|---|
| 全期 | Ora 官网（演示视频、交互图、脚注、每段演示的原始日志都在这里） | <https://ora-omni.github.io/> |
| 全期 | 开源仓库 amazon-far/Ora（推理代码、真机和仿真接口，Apache 2.0） | <https://github.com/amazon-far/Ora> |
| 全期 | 权重 Amazon-FAR/Ora-BF16（Apache 2.0） | <https://huggingface.co/Amazon-FAR/Ora-BF16> |
| 概览 · 第 3、4 页 | 在线 Playground（不用登录，打开就是仿真里的双臂） | <https://huggingface.co/spaces/Amazon-FAR/Ora> |
| 概览 · 第 5 页 | π0: A Vision-Language-Action Flow Model for General Robot Control | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 概览 · 第 6 页 | CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation（官网讲大模型当 Agent 时引的） | [arXiv:2603.22435](https://arxiv.org/abs/2603.22435) |
| 概览 · 第 6 页 | OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies（同上） | [arXiv:2610.02459](https://arxiv.org/abs/2610.02459) |
| 架构 · 第 9 页 | 底座 Qwen3.5-9B | <https://huggingface.co/Qwen/Qwen3.5-9B> |
| 架构 · 第 11 页；推理 · 第 24 页 | Gated Delta Networks: Improving Mamba2 with Delta Rule（24 层线性注意力的做法） | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) |
| 架构 · 第 12 页 | Finite Scalar Quantization: VQ-VAE Made Simple（动作编码用的量化） | [arXiv:2309.15505](https://arxiv.org/abs/2309.15505) |
| 架构 · 第 13 页 | RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 架构 · 第 13 页 | OpenVLA: An Open-Source Vision-Language-Action Model | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 架构 · 第 13 页 | FAST: Efficient Action Tokenization for Vision-Language-Action Models | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 训练 · 第 17 页 | DAgger：A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) |
| 训练 · 第 18 页 | Dr. GRPO：Understanding R1-Zero-Like Training: A Critical Perspective | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |
| 训练 · 第 18 页；收尾 · 第 41 页 | π1 技术报告 PDF（第 63 期讲过，这里拿来对比） | <https://physicalintelligence.company/download/pi1.pdf> |
| 推理 · 第 24 页 | StreamingVLM: Real-Time Understanding for Infinite Video Streams（官网说 KV cache 怎么删受它启发） | [arXiv:2510.09608](https://arxiv.org/abs/2510.09608) |
| 推理 · 第 27 页 | Fast Inference from Transformers via Speculative Decoding（投机解码） | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) |
| 数据 · 第 29 页 | Amazon-FAR/Ora-DFlash2-BF16（草稿模型；210 条真机样本在它的 calibrations/ 里，Apache 2.0） | <https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16> |
| 结果 · 第 36 页 | ABC：Scalable Behavior Cloning with Open Data, Training, and Evaluation（29 个 ABC 任务从这来） | [arXiv:2606.27375](https://arxiv.org/abs/2606.27375) |
| 结果 · 第 37 页 | RoboColosseum 榜单（双臂 YAM 开放赛道，每小时更新） | <https://robocolosseum.ai/leaderboard?robot=yam&track=open> |
| 结果 · 第 37 页 | Robocurve（RoboDojo-RC 第一档；Ora 的 120 次真机在它的 All runs 页） | <https://robocurve.org/all-runs/> |

## 笔记

- [`notes/技术事实核查.md`](notes/技术事实核查.md)：41 页每页数字和说法的出处（官网正文、脚注、真机日志、开源代码、榜单），每条标「已核 / 自测 / 实测 / 自统计 / 推算 / 推断 / 示意」；开头列了最容易看错的 9 条，最后是没核到的。

## Slides

- [`slides/deck.html`](slides/deck.html)：视频里用的 PPT，HTML 格式，下载后用 Chrome 打开即可，方向键翻页（快捷键和每页讲什么见 [`slides/使用说明.md`](slides/使用说明.md)）
- [`slides/预览-全部页面.png`](slides/预览-全部页面.png)：全部页面缩略图，不想下载时先看这张

> 官网的 11 段演示视频仓库里不放，换成了片段的一帧（第 34 页是每一步一张静图），原片在 Ora 官网。自己录的 5 段 Playground 试玩（第 3、4 页）和自己跑的 2 局仿真（第 26、33 页）在 `slides/media/` 里，离线可看。分步页（第 9、16、21、22、34 页）按 `J` 走一步、`K` 退一步。
