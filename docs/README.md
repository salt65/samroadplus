# SAM-Road++ 分割模型与下一步实验分析（汇总索引）

> 本目录汇总两轮分析的结论：**(1)** 项目分割部分使用的模型 / 权重 / 出处；**(2)** 在现有 `Baseline + GraphSAGE scale` 实验表基础上，"连边阈值诊断 → 一层 GraphSAGE 边权门控 → 两层对照"这条路线的可行性分析。
>
> 生成时间：2026-10-27 · 对应代码版本：工作区当前状态

---

## 文档索引

> **单文件版**：[SAM-Road++-分析汇总.md](SAM-Road++-分析汇总.md) —— 下列 01–06 七篇的合并版（去重、按叙事顺序重排），适合一次性通读或直接交付；分册保留，便于单独引用。

| 文档 | 内容 | 适用场景 |
|---|---|---|
| [01-segmentation-model.md](01-segmentation-model.md) | 分割部分用的是哪个模型、哪份权重、发表时间、GitHub 链接 | 写论文/答辩需要交代 backbone 出处 |
| [02-experiment-results.md](02-experiment-results.md) | 现有 4×2 实验表的解读：工作点、兑换率、两数据集的差异 | 判断"提阈值"值不值得做 |
| [03-measurement-validation.md](03-measurement-validation.md) | 三个必须先修的测量问题（可训练 scale、指标随机性、阈值选在 val） | **开始任何新实验之前的检查清单** |
| [04-edge-threshold-diagnosis.md](04-edge-threshold-diagnosis.md) | 连边阈值诊断的完整实施方案（dump、前沿曲线、误差分解、三个免重训杠杆） | 下一步第一件事 |
| [05-graphsage-edge-gating.md](05-graphsage-edge-gating.md) | 一层边权门控的设计与坑；两层 GraphSAGE 对照的不干净之处 | 阈值路线失败后的主攻方向 |
| [06-feasibility-decision.md](06-feasibility-decision.md) | 可行性判定表、go / no-go 判据、成本估计、时间线 | 决策与排期 |

---

## 一页结论

### 分割模型

| 项 | 值 |
|---|---|
| 模型 | **SAM ViT-B**（`ImageEncoderViT`，depth 12 / embed 768 / heads 12） |
| 权重 | `sam_vit_b_01ec64.pth`（官方 ViT-B，约 375 MB） |
| 本地路径 | `sam_ckpts/sam_vit_b_01ec64.pth` |
| 论文 | *Segment Anything*，arXiv:2304.02643 |
| 发表时间 | **2023-04-05**（arXiv v1，代码与权重同日发布）；正式发表于 ICCV 2023 |
| GitHub | <https://github.com/facebookresearch/segment-anything> |
| 项目论文 | arXiv:2411.16733，**2024-11-23** |
| 项目仓库 | <https://github.com/earth-insights/samroadplus> |

关键细节：**SAM 只贡献预训练编码器权重**，分割头是项目自己训练的解码器（默认 `USE_SAM_DECODER: False`，用 4 层转置卷积输出 2 通道）；SAM-Road++ 自身训练好的权重**未发布**（README TODO 未勾选）。

### 三个步骤的可行性

| 步骤 | 可行性 | 成本 | 结论 |
|---|---|---|---|
| 连边阈值诊断 | **高，必做** | 1–2 天 + 指标机时 | 成本最低、信息量最大，可能直接免掉重训 |
| 全局提阈值保 APLS | **偏低**（City 有机会，SpaceNet 基本不行） | 低（复用诊断） | APLS 与断连强耦合；需配"连通性保护" |
| 一层 GraphSAGE 边权门控 | **中高，最对症** | 2–3 天 + 1 次重训 | 当前无差别邻域平滑正是伪边的直接来源 |
| 两层 GraphSAGE 对照 | 高 | 1 次重训 | 不是干净对照（深度与残差幅度同时变） |

### 一句话判断

现有表格里 City-Scale 的 `scale=0.15` 用 **+0.14 的 R** 换来 **−0.58 的 P** 和 **+1.43 的 APLS**，说明 GraphSAGE 翻转的是**少量关键桥接边**而非均匀加边——这正是"定向剪枝能保住 APLS"的前提假设，也是诊断阶段要证伪/证实的第一件事；而 SpaceNet 的 APLS 增益与 R 绑定（+1.36 R 换 +1.52 APLS），提阈值在本数据集上基本不可行。

> **开始前先做**：确认三行 `scale` 的实际收敛值与 per-image 方差。若 F1 差异本就落在噪声内，后续所有曲线都建在沙子上。
