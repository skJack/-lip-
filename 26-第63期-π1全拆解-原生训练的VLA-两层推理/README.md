# 第 63 期 · 模型拆解

**视频标题**：π1 全拆解：原生训练的 VLA，能独立干将近 7 分钟的活

拆 Physical Intelligence 2026-12-16 发布的 π1，按读一篇论文的顺序走：架构 → 训练 → 数据 → 推理 → 拿官网回放走一遍 → 怎么量 → 结果。π1 和之前的 VLA 最大的不同，是底座从纯文字的 Qwen3 8B 起步、视觉编码器从零训，互联网图文视频、人的第一视角视频和机器人数据放进同一次预训练，动作从第一天就在里面。生成专家出连续动作、训练时顺带预测未来画面，价值专家给每段动作打分；用的时候靠画面记忆、文字记忆和两层推理（任务层 / 动作层，同一个主干靠标签分层）撑住长任务。最后是结果和要打的折扣：考题没公开、长任务都另外微调过、权重不开放。

## 这期的材料从哪来

下表是 deck 里用到的论文（arXiv 链接）、官网页面和采访，每页数字的出处在 `notes/技术事实核查.md`。π1 本身只有官网博客和一份技术报告 PDF，没有上 arXiv；deck 里的视频都来自官网博客，仓库里不放，视频页换成了片段的一帧。

| 类型 | 材料 | 链接 |
|---|---|---|
| 全期 | Physical Intelligence：π1 官网博客（视频、推理回放、交互图都来自这里） | <https://physicalintelligence.company/blog/pi1> |
| 全期 | π1 技术报告 PDF（官网博客的 Paper 链接） | <https://physicalintelligence.company/download/pi1.pdf> |
| 概览 · 第 2 页 | π0: A Vision-Language-Action Flow Model for General Robot Control | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 概览 · 第 2 页 | π0.5: a Vision-Language-Action Model with Open-World Generalization | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 概览 · 第 2 页；训练 · 第 15 页 | π*0.6: a VLA That Learns From Experience（RECAP） | [arXiv:2511.14759](https://arxiv.org/abs/2511.14759) |
| 训练 · 第 13、14 页；数据 · 第 18 页 | π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities | [arXiv:2604.15483](https://arxiv.org/abs/2604.15483) |
| 训练 · 第 13 页 | BAGEL：Emerging Properties in Unified Multimodal Pretraining（π0.7 的世界模型从它起步） | [arXiv:2505.14683](https://arxiv.org/abs/2505.14683) |
| 架构 · 第 6–8 页 | Qwen3 Technical Report（π1 主干从 Qwen3 8B 纯文字模型起步） | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |
| 架构 · 第 8 页；训练 · 第 14 页 | Wan: Open and Advanced Large-Scale Video Generative Models（冻住的视频 VAE） | [arXiv:2503.20314](https://arxiv.org/abs/2503.20314) |
| 训练 · 第 11、12 页 | SigLIP 2（视觉编码器对比对象） | [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) |
| 训练 · 第 11、12 页；结果 · 第 37 页 | Qwen3-VL Technical Report（视觉编码器对比对象、换现成主干的消融） | [arXiv:2511.21631](https://arxiv.org/abs/2511.21631) |
| 数据 · 第 18 页；推理 · 第 21 页 | MEM: Multi-Scale Embodied Memory for Vision Language Action Models（记忆的做法） | [arXiv:2603.03596](https://arxiv.org/abs/2603.03596) |
| 数据 · 第 18 页；推理 · 第 22 页 | EgoLAP: Learning from Egocentric Human Data through Language-Action Reasoning（动作层推理的做法） | [arXiv:2610.08726](https://arxiv.org/abs/2610.08726) |
| 收尾 · 第 45 页 | Fortune：Physical Intelligence unveils π1 as OpenAI's Skydive sparks robotics debate（Levine 的原话） | <https://fortune.com/2026/12/16/physical-intelligence-unveils-a-new-robot-brain-as-openais-skydive-fuels-talk-of-a-chatgpt-moment-for-robotics/> |

## 笔记

- [`notes/技术事实核查.md`](notes/技术事实核查.md)：45 页每页数字和说法的出处（论文章节、图号、官网数据），每条标「已核 / 转引 / 推算 / 示意 / 判断 / 未核实」；标「示意」的是编的算例。

## Slides

- [`slides/deck.html`](slides/deck.html)：视频里用的 PPT，HTML 格式，下载后用 Chrome 打开即可，方向键翻页（快捷键和每页讲什么见 [`slides/使用说明.md`](slides/使用说明.md)）
- [`slides/预览-全部页面.png`](slides/预览-全部页面.png)：全部页面缩略图，不想下载时先看这张

> 这期 9 段视频都来自 PI 官网博客，仓库里不放视频文件，视频页换成了片段的一帧。分步页（第 7、15、22、24、27 页）按 `J` 走一步、`K` 退一步。
