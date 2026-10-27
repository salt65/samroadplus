# SAM-Road++ 分析汇总：分割模型溯源 + 下一步实验可行性

> **文档性质**：单一汇总文档（由 `docs/` 下 7 篇分册合并而成，内容去重、按叙事顺序重排）
> **覆盖范围**：分割部分的模型与权重溯源；现有 `Baseline + GraphSAGE scale` 实验表解读；测量修正清单；连边阈值诊断方案；一层 GraphSAGE 边权门控与两层对照；可行性判定与排期。
> **对应代码**：工作区当前状态 · 生成时间：2026-10-27

---

## 目录

**第一部分 · 分割模型溯源**
1. 结论表
2. 代码证据（配置 / 结构 / 权重加载 / 分割头）
3. 备用分支：不用 SAM 时的权重
4. 项目自身：论文、仓库、权重发布状态

**第二部分 · 现有实验数据解读**
5. 原始表与逐步差分
6. 三个核心观察
7. 指标口径提醒
8. 这张表支持什么、不支持什么

**第三部分 · 测量修正（动手前必做）**
9. 三个必须先修的问题
10. 几乎免费的可信度提升
11. 检查清单

**第四部分 · 连边阈值诊断方案**
12. 目标与现状
13. Step 0：先 dump 再扫描
14. Step 1：前沿曲线
15. Step 2：误差分解
16. Step 3：三个免重训的精度杠杆
17. Step 4：自适应阈值（可选）
18. 交付物与常见坑

**第五部分 · 门控与对照实验**
19. 现状：三个具体问题
20. 为什么门控对症
21. 门控信号：能用什么、不能用什么
22. 实现方案
23. 主要风险：训练/推理节点分布不一致
24. 两层 GraphSAGE 作为对照：不干净但值得做
25. 实验矩阵

**第六部分 · 可行性判定与排期**
26. 总判定表
27. 为什么是"偏低"而不是"不行"
28. 决策树
29. go / no-go 量化判据
30. 排期
31. 风险台账
32. 各结果对应的论文写法
33. 代码位置速查

---

## 摘要（先看这一节）

### 分割模型

| 项 | 值 |
|---|---|
| 模型 | **SAM ViT-B**（`ImageEncoderViT`，depth 12 / embed 768 / heads 12 / 全局注意力层 `[2,5,8,11]`） |
| 权重 | `sam_vit_b_01ec64.pth`（官方 ViT-B，约 375 MB，91M 参数） |
| 本地路径 | `sam_ckpts/sam_vit_b_01ec64.pth` |
| 论文 | *Segment Anything*，arXiv:2304.02643 |
| 发表时间 | **2023-04-05**（arXiv v1 提交，代码与权重同日发布）；正式发表于 **ICCV 2023** |
| GitHub | <https://github.com/facebookresearch/segment-anything> |
| 项目论文 | arXiv:2411.16733，**2024-11-23** |
| 项目仓库 | <https://github.com/earth-insights/samroadplus> |

**关键细节**：SAM 只贡献预训练编码器权重，分割头是项目自己训练的解码器（默认 `USE_SAM_DECODER: False`，4 层转置卷积输出 2 通道）；SAM-Road++ 自身训练好的权重**未发布**。

### 三个步骤的可行性

| 步骤 | 可行性 | 成本 | 结论 |
|---|---|---|---|
| 连边阈值诊断 | **高，必做** | 1–2 天 + 指标机时 | 成本最低、信息量最大，可能直接免掉重训 |
| 全局提阈值保 APLS | **偏低**（City 有机会，SpaceNet 基本不行） | 低（复用诊断） | APLS 与断连强耦合，需配"连通性保护" |
| 一层 GraphSAGE 边权门控 | **中高，最对症** | 2–3 天 + 1 次重训 | 当前无差别邻域平滑正是伪边直接来源 |
| 两层 GraphSAGE 对照 | 高 | 1 次重训 | 不是干净对照（深度与残差幅度同时变） |

### 一句话判断

City-Scale 的 `scale=0.15` 用 **+0.14 的 R** 换来 **−0.58 的 P** 和 **+1.43 的 APLS**，说明 GraphSAGE 翻转的是**少量关键桥接边**而非均匀加边——这正是"定向剪枝能保住 APLS"的前提假设，也是诊断阶段要证实/证伪的第一件事；而 SpaceNet 的 APLS 增益与 R 绑定（+1.36 R 换 +1.52 APLS），提阈值在本数据集上基本不可行。

> **开始前先做**：确认三行 `scale` 的实际收敛值与 per-image 方差。若 F1 差异本就落在噪声内，后续所有曲线都建在沙子上。

---

# 第一部分 · 分割模型溯源

## 1. 结论表

| 项目 | 内容 |
|---|---|
| 骨干模型 | **SAM ViT-B**（Segment Anything Model，ViT-B 变体） |
| 具体类 | `segment_anything.modeling.image_encoder.ImageEncoderViT` |
| 结构参数 | depth 12 / embed_dim 768 / num_heads 12 / 全局注意力层 `[2, 5, 8, 11]` / patch 16 / window 14 |
| 权重文件 | `sam_vit_b_01ec64.pth`（官方 ViT-B checkpoint，约 375 MB，91M 参数） |
| 本地路径 | `sam_ckpts/sam_vit_b_01ec64.pth` |
| 论文 | *Segment Anything* |
| 作者 | Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, Ross Girshick（Meta AI / FAIR） |
| 发表时间 | **2023 年 4 月 5 日**（arXiv:2304.02643 v1 提交，代码与权重同日放出）；正式发表于 **ICCV 2023** |
| GitHub | <https://github.com/facebookresearch/segment-anything> |
| arXiv | <https://arxiv.org/abs/2304.02643> |
| 权重下载 | <https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth> |

---

## 2. 代码证据

### 2.1 配置层

所有现成配置都把版本钉死在 ViT-B：

- [base.yaml:6-7](../config/city-scale/toponet_vitb_512/base.yaml#L6-L7)（City-Scale）
  ```yaml
  SAM_VERSION: "vit_b"
  SAM_CKPT_PATH: "sam_ckpts/sam_vit_b_01ec64.pth"
  ```
- [toponet_vitb_256_spacenet_base.yaml:6-8](../config/space/toponet_vitb_256_spacenet_base.yaml#L6-L8)（SpaceNet）—— 同样指向 `sam_vit_b_01ec64.pth`

### 2.2 结构层

- `NO_SAM: False` 时走 SAM 分支，构造 `ImageEncoderViT`（[model.py:586-601](../model.py#L586-L601)）
- `SAM_VERSION` 只在 `vit_b / vit_l / vit_h` 中三选一，ViT-B 对应 768/12/12（[model.py:546-552](../model.py#L546-L552)）
- 归一化常量取自 SAM 论文的 ImageNet 统计量（[model.py:574-579](../model.py#L574-L579)）

### 2.3 权重加载

- 读取 `config.SAM_CKPT_PATH`（[model.py:719-720](../model.py#L719-L720)）
- **位置编码重采样**：SAM 原生输入是 1024，本项目输入是 512（City）或 256（SpaceNet），因此对 `image_encoder.pos_embed` 做双线性插值、对全局注意力层的 `rel_pos` 做相应缩放（[model.py:749-779](../model.py#L749-L779)），注释标明这套做法 "Copied from SAMed"
- 按 `name + shape` 双重匹配做 `strict=False` 加载（[model.py:732-747](../model.py#L732-L747)）

### 2.4 分割头（重要）

**SAM 只提供编码器，不提供最终分割结果。** 默认配置 `USE_SAM_DECODER: False`：

- **不使用** SAM 的 `MaskDecoder` / `PromptEncoder`；`prompt_encoder` 即使构造出来也只用来产生空 embedding，且参数被冻结（[model.py:602-612](../model.py#L602-L612)）
- 实际分割头是 4 层 `ConvTranspose2d` 的 naive decoder，输出 **2 通道**（关键点 + 道路 mask）（[model.py:625-637](../model.py#L625-L637)）
- 若把 `USE_SAM_DECODER` 打开，才启用 SAM 原生 `MaskDecoder`（`num_multimask_outputs=3`，[model.py:613-624](../model.py#L613-L624)）

因此准确表述应为：**"以 SAM ViT-B 预训练权重初始化的视觉编码器 + 自行训练的轻量分割解码器"**，而不是"用 SAM 做分割"。

---

## 3. 备用分支：不用 SAM 时的权重

`NO_SAM: True` 时改用 `vitdet.VITBEncoder`，加载 ImageNet-1k + MAE 预训练的 ViT-B：

- [vitdet.py:53](../vitdet.py#L53) → `sam_ckpts/mae_pretrain_vit_base.pth`
- 该分支依赖 detectron2 的 `ViT`（[vitdet.py:12](../vitdet.py#L12)）

**但所有现成配置都是 `NO_SAM: False`**，所以实际训练/推理走的都是 SAM ViT-B 分支，MAE 权重只是备用。

---

## 4. 项目自身

| 项 | 值 |
|---|---|
| 论文 | *Towards Satellite Image Road Graph Extraction: A Global-Scale Dataset and A Novel Method*（SAM-Road++） |
| arXiv | <https://arxiv.org/abs/2411.16733> |
| 提交时间 | **2024 年 11 月 23 日** |
| GitHub | <https://github.com/earth-insights/samroadplus> |
| 引用 key | `yin2024satelliteimageroadgraph` |

**注意**：README 的 TODO 里 "Add trained checkpoints" **未勾选**（[README.md:131](../README.md#L131)），即 SAM-Road++ 自己训练好的分割/拓扑权重并未发布，需按 README 用 City-Scale / SpaceNet / Global-Scale 数据自行训练，产物在 `lightning_logs/` 下。

**一句话总结**：分割部分 = **2023-04-05 发布的 SAM ViT-B**（`facebookresearch/segment-anything`，权重 `sam_vit_b_01ec64.pth`）作为预训练编码器 + SAM-Road++（2024-11-23，`earth-insights/samroadplus`）自行训练的解码器。

---

# 第二部分 · 现有实验数据解读

## 5. 原始表与逐步差分

### 5.1 原始表

| 行 | City F1 | City P | City R | City APLS | SN F1 | SN P | SN R | SN APLS |
|---|---|---|---|---|---|---|---|---|
| Baseline | 79.53 | 89.13 | 72.18 | 66.10 | 79.63 | 92.49 | 69.91 | 68.57 |
| + scale=0.05 | 79.38 | 88.74 | 72.20 | 65.64 | 79.63 | 92.02 | 70.17 | 69.05 |
| + scale=0.10 | **79.88** | 88.20 | **73.34** | 66.47 | 80.10 | 92.26 | 70.77 | **70.17** |
| + scale=0.15 | 79.42 | 88.55 | 72.32 | **67.53** | **80.40** | 92.22 | **71.27** | 70.09 |

（粗体按原图标注的最佳值）

### 5.2 City-Scale 差分

| 行 | ΔP | ΔR | ΔF1 | ΔAPLS |
|---|---|---|---|---|
| scale=0.05 | −0.39 | +0.02 | −0.15 | −0.46 |
| scale=0.10 | −0.93 | +1.16 | +0.35 | +0.37 |
| scale=0.15 | −0.58 | **+0.14** | −0.11 | **+1.43** |

### 5.3 SpaceNet 差分

| 行 | ΔP | ΔR | ΔF1 | ΔAPLS |
|---|---|---|---|---|
| scale=0.05 | −0.47 | +0.26 | 0.00 | +0.48 |
| scale=0.10 | −0.23 | +0.86 | +0.47 | +1.60 |
| scale=0.15 | −0.27 | +1.36 | +0.77 | +1.52 |

---

## 6. 三个核心观察

### 6.1 两个数据集的机制不同（最关键的一条）

**City-Scale：结构驱动。** `scale=0.15` 只让 R 涨 0.14，却让 APLS 涨 1.43。R 几乎没动而 APLS 大涨，说明 GraphSAGE 翻转的是**少量关键桥接边**——补上后路径打通、APLS 跃升；同时它又翻转了一批**短程伪边**，导致 P 掉 0.58 而 R 基本不动。

**SpaceNet：覆盖驱动。** R 涨 1.36 才换来 APLS 涨 1.52，APLS 增益与 R 绑定在一起。

**推论：**

- City 的 APLS 与 R 弱耦合 → "剪掉中低分伪边、保留桥接边"在原理上有空间 → **提阈值 / 定向剪枝有机会**
- SpaceNet 的 APLS 跟 R 一起走 → 提阈值几乎必然拿 APLS 换 P → **本数据集上阈值路线基本不可行**

### 6.2 工作点已在 F1 最优附近

P ≈ 89 / R ≈ 72（City），P ≈ 92 / R ≈ 70（SpaceNet）：模型本来就偏保守，**约束在 recall 侧，不在 precision 侧**。

若只求 F1 不掉，以 City baseline（F1 = 79.53）反解 F1 等值线：

| P 提升 | 允许的 R 下降 |
|---|---|
| +0.5 | −0.70 |
| +1.0 | −1.02 |
| +2.0 | −1.63 |

即 **P 每涨 1 点，R 最多只能跌 1.0–1.6 点**。而 PR 曲线在 F1 最优点附近的斜率大约就是 1:1，所以"提阈值"这个杠杆的兑换率本来就不划算——除非目标函数里 APLS 的权重明显高于 F1。

### 6.3 排名翻转 ⇒ 噪声可能大于差异

- City：最佳 F1 在 scale=0.10，最佳 APLS 在 scale=0.15
- SpaceNet：恰好相反（最佳 F1 在 0.15，最佳 APLS 在 0.10）

两个数据集上互相矛盾的排序，说明 **0.1–0.4 个点的差异很可能落在单 seed 训练噪声内**。在建立任何"scale 越大越好/越小越好"的叙事之前，必须先拿到误差棒。

---

## 7. 指标口径提醒

- 表中的 **F1 不是独立指标**：它由 TOPO 的 Precision / Recall 调和平均而来（[topo.py:18-22](../cityscale_metrics/topo.py#L18-L22)），所以 F1 与 P/R 天然自洽。
- **TOPO** 是 Sat2Graph 的随机游走（marble-hole）匹配指标，反映局部连通结构，不是简单的节点计数。
- **APLS** 单独由 Go 管线在图文件上计算（[apls.py](../cityscale_metrics/apls.py)）。
- 两者都在**剪枝后的图**上计算，因此改变 `TOPO_THRESHOLD` 会同时改变两个指标，且会改变 TOPO 的采样总体（见第三部分）。

---

## 8. 这张表支持什么、不支持什么

**支持：**

- GraphSAGE 确实带来 APLS 增益（City +1.43，SpaceNet +1.52/+1.60），且 City 上不是靠堆 recall 换来的
- "定向剪枝 / 门控可以保住 APLS 同时回收 P"这个假设**值得检验**

**不支持：**

- 任何关于 scale 最优值的结论（噪声未排除）
- 任何"提阈值对所有数据集都有效"的推广（SpaceNet 机制不同）
- 把 F1 的微小差异当作真实排序

---

# 第三部分 · 测量修正（动手前必做）

> 这三条不解决，后面所有 P–APLS 前沿曲线都不可信。预计半天可全部完成。

## 9. 三个必须先修的问题

### 问题 1：`gnn_res_scale` 是可训练参数，不是常数

**证据：** [model.py:338-339](../model.py#L338-L339)

```python
self.graphsage = GraphSAGE1Layer(self.hidden_dim)
self.gnn_res_scale = nn.Parameter(torch.tensor(self.config.GRAPHSAGE_RES_SCALE))
```

`nn.Parameter` 意味着它会随训练漂移。表里的 `scale=0.05 / 0.10 / 0.15` 若只是**初始化值**，那么训练结束后三个 run 的真实 scale 可能都收敛到相近的水平——那这三行就是在比较噪声。

**要做的事：**

1. 从三个 checkpoint 中直接读出 `topo_net.gnn_res_scale`（或旧命名 `topo_net.graphsage_res_scale`，[inferencer.py:301-319](../inferencer.py#L301-L319) 有兼容逻辑）的最终值。
2. 若三者最终值接近 → 表格差异主要是噪声，需重跑多 seed。
3. 若三者最终值明显不同 → 说明初始化确实影响了收敛到的解，结论可用；但论文里必须写清"报告的是初值，收敛值为 X"。
4. **后续所有 run 都记录该值**（wandb 里加一个 `log`），否则无法解释实验结果。

> 若想把它变成干净的消融变量，可改成 `requires_grad=False` 的 buffer，或加开关 `GRAPHSAGE_SCALE_TRAINABLE`，让"固定 scale"和"可学 scale"两种设置都能跑。

### 问题 2：TOPO 指标内部有随机性，且分母会随阈值变化

**2.1 随机抽样，没有固定种子**

**证据：** [topo/topo.py:611](../cityscale_metrics/topo/topo.py#L611)

```python
nid = random.choice(candidateNode.keys())
```

代码中未见任何 `random.seed(...)`。TOPO 的 P/R 是在**随机抽取的候选节点**上做随机游走匹配得到的，意味着：

- 同一份预测图，重复评估会得到不同的 P/R
- 0.1–0.3 个点的差异可能纯属指标噪声

**要做的事：** 在评估脚本入口固定 `random.seed(0)`；或同一份图重复评估 3–5 次取均值与标准差，报告噪声底。

**2.2 分母（采样总体）随预测图变化**

`candidateNode` 只收录**出现在边里的节点**（[topo/topo.py:601-602](../cityscale_metrics/topo/topo.py#L601-L602)）：

```python
candidateNode[n1] = 1
candidateNode[n2] = 1
```

后果：**提高连边阈值 → 边变少 → 有边的节点变少 → 被抽样的节点总体改变**。P 的上升里会有一部分来自"分母里少了一批差节点"，而不是真实质量提升。

**要做的事：** 报告阈值扫描结果时，同时记录 `len(candidateNode)` / 抽样节点数，证明 P 的提升不是纯粹的总体变化；或实现"固定锚点"版本（用同一批锚点比较不同阈值）。

### 问题 3：阈值必须在 val 上选，不能在测试集上选

**现状：**

- 代码里**有** val 划分：City-Scale 的 `x % 20 == 18` 共 9 个 tile（[dataset.py:97-99](../dataset.py#L97-L99)）
- 但 TOPO 评估脚本**硬编码**了 27 个 tile：`8, 9, 19, 28, 29, 39, ...`（[topo/main.py:75-103](../cityscale_metrics/topo/main.py#L75-L103)），正好是 test 集（`x%10==9` ∪ `x%20==8`）
- `TOPO_THRESHOLD`（City 0.4834 / SpaceNet 0.5225）来源不明
- `compute_threshold/compute_best_threshold.py` **只覆盖 mask 的 kp / road 阈值**（uint8 直方图扫 F1），**没有 topo 阈值的调参脚本**

**风险：** 接下来要"提阈值涨 P"。如果这个阈值是在这 27 个测试 tile 上挑的，"涨 P"立刻会被审稿人质疑成测试集过拟合。

**要做的事：**

1. 把 9 个 val tile 接进 TOPO / APLS 评估管线，形成 **val 选阈值 → test 只评一次** 的流程。
2. 若时间紧，至少把 27 个 test tile 随机劈成两半（选阈值用 A，报结果用 B），并在论文里说明。

---

## 10. 几乎免费的可信度提升

`topo.json` 与 `apls.json` 里已经存了 **per-image** 的 P/R/APLS 列表（[topo.py:32-39](../cityscale_metrics/topo.py#L32-L39)、[apls.py:37-38](../cityscale_metrics/apls.py#L37-L38)）。基于它们可以做：

- **配对检验**：同一批图像上 baseline vs 新方法，Wilcoxon signed-rank 检验
- **Bootstrap CI**：对 per-image 值重采样 1000 次，给出均值差的 95% 置信区间
- **效应量**：报告 win/tie/loss 图像数，比单点均值更直观

这套分析不需要重训、不需要重跑模型，**半小时内就能给出"现有 +1.43 APLS 到底显不显著"的答案**。强烈建议作为这一轮的第一步。

---

## 11. 检查清单

- [ ] 读出三个 checkpoint 的 `gnn_res_scale` 最终值
- [ ] 评估脚本固定 `random.seed`，或重复 3 次取均值±std
- [ ] 记录每次评估的候选节点数
- [ ] 建立 val 选阈值的流程（9 个 val tile）
- [ ] 用 per-image 列表做配对检验 + bootstrap CI
- [ ] 确认现有 `TOPO_THRESHOLD` 当初是在哪个集合上定的

---

# 第四部分 · 连边阈值诊断方案

> 目标不是"画一条曲线"，而是回答一个决策问题：
> **是否存在阈值 t，使得 P ≥ baseline P 且 APLS ≥ baseline APLS（允许 −0.1 容差）？**
> 若存在 → 直接改配置，**不用重训**；若不存在 → 进入第五部分。

## 12. 目标与现状

### 12.1 为什么这件事值得先做

- **成本最低**：纯推理 + 离线扫描，不训练
- **信息量最大**：一次就能同时回答"阈值有没有用""FP 集中在哪""APLS 是结构性还是覆盖性"
- **可复用**：dump 出的边分数是后续门控实验的基础设施
- 有可能**直接免掉一次 170 epoch 的重训**

### 12.2 现状：阈值在推理循环内部就剪掉了

**证据：** [inferencer.py:274-280](../inferencer.py#L274-L280)

```python
# avg edge scores and filter
pred_edges = []
for edge, score_sum in edge_scores.items():
    score = score_sum / edge_counts[edge]
    if score > config.TOPO_THRESHOLD:
        pred_edges.append(edge)
pred_edges = np.array(pred_edges).reshape(-1, 2)
```

也就是说：

- 每条无向边（跨 patch 聚合后）有一个**平均分数**
- 阈值一换，就必须**重跑一遍 GPU 推理 + 外部指标管线**
- 边分数和投票数只在内存里，跑完就丢

---

## 13. Step 0：先 dump，再扫描（关键改造）

### 13.1 要存的东西

每条候选边一行：

| 字段 | 含义 | 来源 |
|---|---|---|
| `src`, `tgt` | 全局节点索引 | `idx_maps` 映射后（[inferencer.py:265-269](../inferencer.py#L265-L269)） |
| `score` | 跨 patch 平均后的连接概率 | `score_sum / edge_counts` |
| `count` | 投票数（被多少个 patch 覆盖） | `edge_counts` |
| `img_id` | 图像 / tile 编号 | `img_idx` |

### 13.2 改造方式

在 `infer_one_img` 返回前，把过滤循环换成"全量返回 + 外部剪枝"：

```python
# 伪代码：保持原有聚合逻辑，但不在这里剪
edges_all = []
for edge, score_sum in edge_scores.items():
    edges_all.append((edge[0], edge[1],
                      score_sum / edge_counts[edge],
                      edge_counts[edge]))
edges_all = np.array(edges_all, dtype=np.float64)
np.savez_compressed(f"{out_dir}/{img_idx}_edges.npz",
                    edges=edges_all, points=pred_nodes)
```

再写一个独立的 `rebuild_and_eval.py`：读 npz → 按任意阈值重建图 → 写出 `prop.p` → 调用现有 TOPO / APLS 管线。

**收益**：GPU 只跑一次；之后每个阈值只花"重建图 + 指标"的时间。这是把诊断成本降一个数量级的关键。

### 13.3 采样策略

指标管线是外部的（TOPO 是 Python 实现，APLS 是 Go 编译产物），每个阈值都要跑全量图，很贵。建议：

1. **粗扫**：5 个 City tile + 5 张 SpaceNet，阈值 `{0.45, 0.50, 0.55, 0.60, 0.65, 0.70}`
2. 找前沿上最有希望的 1–2 个点
3. **全量**：只对这两个点跑完整测试集

---

## 14. Step 1：P–R–F1–APLS vs 阈值 前沿曲线

两个数据集**分开画**（机制不同，见第二部分）。

图上必须标出：

- baseline 的工作点（P=89.13, APLS=66.10 on City）
- GraphSAGE scale=0.15 的工作点（P=88.55, APLS=67.53）
- **目标区域**：`P ≥ 89.13` 且 `APLS ≥ 66.10` 的矩形

判读方式：

| 现象 | 解释 | 决策 |
|---|---|---|
| 前沿穿过目标区域 | 阈值足够 | 定阈值，收工 |
| 前沿逼近但 APLS 先崩 | 剪枝伤到了桥接边 | 上门控，或上"连通性保护" |
| P 几乎不涨 | 分数不可分 / FP 是高分 | 直接上门控，别浪费时间 |
| APLS 与 P 同向上升 | 伪边本身在拉低 APLS | 好消息，阈值 + 保护即可 |

---

## 15. Step 2：误差分解（诊断的真正价值）

单纯看曲线不够，必须知道 **FP 长什么样**。四张图/表：

### 15.1 分数可分性

把候选边按 GT 标签分组，画 score 直方图，算 **AUC**。

- AUC ≳ 0.90 → 阈值有空间
- AUC ≲ 0.80 → 别再调阈值，分数没有区分力

### 15.2 边集合 diff（baseline vs scale=0.15）

固定同一阈值，比较两份预测的边集合：

| 类别 | 含义 | 关注点 |
|---|---|---|
| TP → FN | 原来的真边被丢了 | 不该发生，若多说明 GNN 有害 |
| FP → TP | 伪边被修正 | 这是 GraphSAGE 的正面贡献 |
| 新增 TP | 新补的真边 | **APLS 增益主要来自这里？** |
| 新增 FP | 新增的伪边 | **P 损失主要来自这里？** |

若"新增 TP"数量很小但都是长边 → 印证"少量关键桥接边"假设。

### 15.3 FP 的分桶画像

对每个 FP 统计：

- **边长**（`||tgt - src||`）
- **两端度数**
- **投票数 `count`**
- **是否跨 patch 边界**

预期（待验证）：FP 集中在**短边 + count=1 + 位于 patch 边界**。若是，则三个免重训杠杆都能直接打到。

### 15.4 删边后的连通性变化

对每个阈值，统计：

- 连通分量数变化
- 被切断的 GT 真边数
- 最大连通分量占比

这一项直接解释 **APLS 掉多少**：APLS 是路径指标，断连的惩罚远大于多余边的惩罚。

---

## 16. Step 3：三个"免重训"的精度杠杆

按性价比排序，全部可以复用 Step 0 的 dump。

### 16.1 投票数过滤（最便宜，先试这个）

`count == 1` 的边只有单个 patch 支持，是天然的"低置信"信号，而且**独立于模型分数**（[inferencer.py:272-273](../inferencer.py#L272-L273) 已经在累加这个量，只是没用）。

```python
keep = (score > t) & (count >= min_count)   # min_count ∈ {1, 2, 3}
```

通常能白捡一部分 precision，且因为只剪"孤立证据"的边，对 APLS 伤害小。

### 16.2 长度感知阈值

长边要求更高分：

```python
thr = t0 + alpha * edge_length   # 或分段阈值
```

物理上合理：长边更可能是伪桥接；而真桥接通常有沿线 mask 证据支撑（`extendline` 已经在算）。

### 16.3 连通性保护（保 APLS 的关键）

剪边后若某连通分量被切断，回填该分量内分数最高的那条边；或做 MST 式补齐。

> **这是"提阈值保 APLS"能否成立的配套条件。** 没有它，APLS 大概率守不住；有了它，才可能实现"剪掉大量伪边、只保留少数关键边"。

注意：连接性保护会略微降低 P（回填的边可能是 FP），需要和阈值一起调。建议先在小样本上验证"回填边的 TP 率"。

---

## 17. Step 4：自适应阈值（可选探索）

若全局阈值效果一般，可试：

- **per-image 分位数阈值**：每张图保留分数最高的 top-k% 边。图像间分数分布差异大时有效。
- **per-image z-score 阈值**：按图内均值/方差归一化后再卡。

两者都可以在 dump 上离线试，零额外成本。

---

## 18. 交付物与常见坑

### 交付物清单

- [ ] `*_edges.npz`：全量候选边分数（一次推理的产物）
- [ ] `rebuild_and_eval.py`：任意阈值重建 + 调指标管线的脚本
- [ ] 图 1：City / SpaceNet 的 P–APLS 前沿（含目标区域矩形）
- [ ] 图 2：score 按 GT 标签的直方图 + AUC
- [ ] 表 1：baseline vs scale=0.15 的边集合 diff 四象限计数
- [ ] 图 3：FP 在"边长 × 投票数"上的热力图
- [ ] 图 4：阈值 vs 连通分量数 / 被切断真边数
- [ ] 结论：是否存在可行阈值点 + 若不存在，FP 画像指向哪条路线

### 常见坑

1. **不要在测试集上挑阈值**：用 9 个 val tile（见第三部分）。
2. **有向 vs 无向**：`edge_scores` 的 key 是 `(src, tgt)`，KNN 会同时产生 `(i,j)` 和 `(j,i)`，两侧各自累计。重建图时注意不要因方向问题把投票数算成两倍而影响 `count` 阈值。
3. **概率断言**：[inferencer.py:271](../inferencer.py#L271) 有 `assert 0.0 <= edge_score <= 1.0`，改动聚合逻辑时别破坏这个前提（NaN 会被替换成 −100.0，见 [inferencer.py:251-256](../inferencer.py#L251-L256)）。
4. **指标随机性**：TOPO 用 `random.choice` 无种子，同一份图重复评估会漂；扫阈值时务必固定种子，否则曲线上的抖动分不清是指标噪声还是真实效应。

---

# 第五部分 · 门控与对照实验

> 前提：不改分割模型。因此节点质量固定，**所有变化都可归因于连边打分**——这个设计是自洽的。

## 19. 现状：三个具体问题

### 19.1 消息传递对"候选邻居"等权平均，完全不看这条边像不像路

**证据：** [graphsage.py:44-53](../graphsage.py#L44-L53)

```python
neigh_sum[b].index_add_(0, src_idx, tgt_feat)
neigh_sum[b].index_add_(0, tgt_idx, src_feat)
...
neigh_mean = neigh_sum / neigh_count.clamp(min=1.0)
```

`pairs` 是半径 64、k=16 的 KNN 候选（推理侧 [inferencer.py:199-218](../inferencer.py#L199-L218)，训练侧同参数 [dataset.py:445-447](../dataset.py#L445-L447)），而 `pairs_valid` **只标 KNN 是否越界，不标真连接**。

后果：GraphSAGE 实际上是在点云上做了一次**无差别局部平滑**。

- 好处：补桥接（附近节点特征趋同 → 更容易连上）
- 坏处：**必然制造伪边**（真邻居和伪邻居被同等对待，区分度被抹平）

这正好对应实验表里"P 掉、APLS 涨"的现象。

### 19.2 只更新了一侧

**证据：** [model.py:399-402](../model.py#L399-L402)

```python
if self.use_graphsage:
    point_features_o = point_features_o + self.gnn_res_scale * self.graphsage(
        point_features_o, pairs, pairs_valid
    )
```

残差只加在 `point_features_o`（原始点特征）上；而 tgt 侧用的是 `point_features`（mask 响应微调后的，[model.py:415-416](../model.py#L415-L416)）。

一层的情况下，GNN 信号只从"起点"侧进入 pair 特征——**不对称设计**。门控版本建议两侧都更新，或至少在消融里明确说明。

### 19.3 门控信号的时间顺序问题

现在是"先 GNN（399 行）→ 后算 line_features（423–424 行）"，而最自然的门控信号（沿线 mask 证据）是在后面才计算的。**要做门控必须先调换顺序。**

---

## 20. 为什么门控是对症的

GraphSAGE 的收益和损失来自同一个机制（邻域平滑）：

- 收益：让"本应相连"的节点特征趋同 → 补桥接
- 损失：让"本不应相连"的节点特征也趋同 → 造伪边

门控的本质是**给每条候选边一个权重**，只让"像路"的邻居传递消息：

```
m_i = Σ_j w_ij · feat_j / Σ_j w_ij        (w_ij ∈ (0,1]，边权)
```

如果门控学到的是"短边低权重、无 mask 证据低权重"，那它就能**定向压掉 19.1 里那批伪边**，同时保留桥接边的消息——这正是"回收 P 而不丢 APLS"所需的机制。

---

## 21. 门控信号：能用什么、不能用什么

| 信号 | 可用性 | 说明 |
|---|---|---|
| 模型自己输出的连接分数 | **不可用** | 循环依赖；训练时等于让 GNN 看答案 |
| `mask_scores` 的 road 通道沿线采样 | **首选** | `extendline` 已实现，150 维，与"这条路像不像路"直接相关 |
| 几何先验（边长、方向差） | 可用 | 便宜、稳定，可与 mask 证据拼一起 |
| 两端度数 / 邻域密度 | 可用 | 需要先算一遍 KNN 度数，代价小 |
| 两个节点的特征相似度 | 可用但有风险 | 退化可能变成另一种平滑 |

**建议**：`w_ij = σ( MLP([line_feat_subset, edge_len, Δdir]) )`，其中 `line_feat_subset` 取 road 通道采样后的低维统计（均值/最大值/分位数），避免直接喂 150 维。

**冗余风险**：`line_features` 已经进了 pair 的 MLP（`pair_proj` 输入 2×128+152，[model.py:343](../model.py#L343)、[model.py:439-441](../model.py#L439-L441)）。再做门控属于"同一信号用两次"。缓解办法：门控只用低维统计量，或用 stop-gradient 让门控承担"路由"而非"判别"的角色。

---

## 22. 实现方案

### 22.1 `graphsage.py`：加权平均（约 5 行）

```python
def forward(self, node_features, pairs, pairs_valid, edge_w=None):
    ...
    w = edge_w[b, valid_edges].unsqueeze(-1)          # [E, 1]
    neigh_sum[b].index_add_(0, src_idx, tgt_feat * w)
    neigh_sum[b].index_add_(0, tgt_idx, src_feat * w)
    neigh_count[b].index_add_(0, src_idx, w)
    neigh_count[b].index_add_(0, tgt_idx, w)
```

保留 `edge_w=None` 时退化为原来的等权平均，**向后兼容旧 checkpoint**。

### 22.2 `model.py`：调换顺序

```
现在：feature_proj → GraphSAGE → gather pairs → extendline → pair_proj → Transformer → logits
改为：feature_proj → gather pairs → extendline → 门控 MLP → GraphSAGE(加权) → pair_proj → Transformer → logits
```

代价：`extendline` 在 GNN 之前对全部候选对计算一次（`B × N_samples × N_pairs` 条线段），显存和耗时都会上升。若吃紧，可只对"低维统计量"做采样（例如沿线段均匀取 8 个点，而不是 `n=15, m=20` 的密集采样）。

### 22.3 `modelinfer.py`：同步镜像

[modelinfer.py:219-222](../modelinfer.py#L219-L222) 与 [modelinfer.py:261-262](../modelinfer.py#L261-L262) 是推理侧对应实现，**必须一起改**，否则训练/推理行为不一致，checkpoint 直接失效。

### 22.4 checkpoint 兼容

新增参数（门控 MLP）会让 `strict=True` 加载失败。参考 [inferencer.py:301-319](../inferencer.py#L301-L319) 已有的兼容做法，加命名映射或用 `strict=False` + 显式报告缺失 key。

---

## 23. 主要风险：训练/推理的节点分布不一致

**训练时**：节点位置来自 **GT 图**的细分点（dataset 从 `graph_label_generators` 采样，[dataset.py:420-441](../dataset.py#L420-L441)），邻居图是"干净"的。

**推理时**：节点来自 **keypoint mask 的 NMS**（[inferencer.py:183-218](../inferencer.py#L183-L218)），包含伪节点，KNN 邻居里混入大量非道路邻居。

后果：**门控是在干净邻居分布上学的，却要在含噪分布上用**，阈值可能整体偏松或偏紧。

缓解：

1. 训练时对节点位置加扰动、随机丢弃一部分候选边（模拟推理的缺失/多余邻居）
2. 训练时按一定比例用"预测节点"构造邻居图（更彻底，但工程量大）
3. 至少在验证集上用**推理式节点**评估一次门控行为，确认没有系统性偏移

> 这条不处理，很可能出现"训练集指标很好、测试集无提升"的典型现象。

---

## 24. 两层 GraphSAGE 作为对照：不干净，但值得做

### 24.1 问题 1：同时改了深度和有效残差幅度

每层都乘同一个 `gnn_res_scale`，两层等于把残差量级也变了。要做干净对照，二选一：

- 两层用**独立**的 scale 初值
- 改成两个残差门：`g1 * msg1 + g2 * msg2`

### 24.2 问题 2：感受野接近 patch 尺度，容易过平滑

64px 半径的一跳 → 两跳约 128px，已接近 City 的 512 patch 的 1/4。TOPO 是局部随机游走匹配、APLS 是路径指标，**过平滑会把节点特征抹平**，收益可能被抵消。

### 24.3 问题 3：自环与 padding

padding 对是 `(src, src)` 自环、`valid=False`（[dataset.py:478-481](../dataset.py#L478-L481)）。二层时第二轮聚合仍要保证自环被 `valid` 掩掉，否则自环会在第二跳变成真实消息。

### 24.4 预期结果

很可能得到"两层不如一层"。**这其实是好消息**：说明增益来自"有没有邻域消息"，而不是模型容量，写论文时是个干净的消融结论。

---

## 25. 实验矩阵建议

| 编号 | 配置 | 目的 |
|---|---|---|
| A | Baseline（无 GNN） | 已有 |
| B | 一层 GNN，等权（现有） | 已有 |
| C | 一层 GNN + 边权门控 | **主实验** |
| D | 一层 GNN + 门控 + 连通性保护 | 保 APLS 的配套 |
| E | 两层 GNN，等权 | 对照 1（深度） |
| F | 两层 GNN + 门控 | 对照 2 |
| G | 一层门控，去掉 mask 证据（只用几何） | 消融：门控信号来源 |

A/B 已有，C/E 优先，F/G 视时间。

---

# 第六部分 · 可行性判定与排期

## 26. 总判定表

| 步骤 | 可行性 | 成本 | 主要风险 | 结论 |
|---|---|---|---|---|
| 阈值诊断（含 dump 边分数） | **高，必做** | 1–2 天 + 指标机时 | 指标随机性、采样总体随阈值变化 | 下一步第一件事 |
| 全局提阈值保 APLS（City） | 偏低但有空间 | 低（复用诊断） | APLS 与断连强耦合 | 必须配"连通性保护" |
| 全局提阈值保 APLS（SpaceNet） | **基本不可行** | 低 | APLS 增益与 R 绑定（+1.36 R 换 +1.52 APLS） | 不在本数据集上走这条路 |
| 一层 GraphSAGE 边权门控 | **中高，最对症** | 2–3 天 + 1 次重训 | 训练/推理节点分布不一致；与已有 line 特征冗余 | 阈值路线失败后的主攻 |
| 两层 GraphSAGE 对照 | 高 | 1 次重训 | 不是干净对照（深度 + 残差幅度）；过平滑 | 值得做，结论大概率"一层够用" |

---

## 27. 为什么是"偏低"而不是"不行"

**支撑"有机会"的三条事实：**

1. **City 上 APLS 增益与 R 弱耦合**：`scale=0.15` 只涨 0.14 的 R 就换来 1.43 的 APLS，说明翻的是少量关键边
2. **伪边的来源是已知机制**：等权邻域平滑（[graphsage.py:44-53](../graphsage.py#L44-L53)）必然同时放大真边和伪边，定向剪枝在原理上能分离二者
3. **有两个独立于模型分数的置信信号尚未使用**：跨 patch 投票数 `edge_counts`、沿线 mask 证据 `extendline`

**压制"乐观"的三条事实：**

1. **工作点已在 F1 最优附近**：P 每涨 1 点，R 最多只能跌 1.0–1.6 点（第二部分等值线表）
2. **APLS 对断连极敏感**：剪掉一条真边造成的路径断裂，惩罚远大于保留一条伪边
3. **TOPO 的 P 上升有一部分是"分母变化"**：`candidateNode` 只含有边的节点（[topo/topo.py:601-602](../cityscale_metrics/topo/topo.py#L601-L602)），剪边会改变采样总体

---

## 28. 决策树

```
Step 0  确认 gnn_res_scale 收敛值 + per-image 方差
        │
        ├─ 方差 >> 表内差异 ──→ 先重跑多 seed，暂不解读表格
        │
        └─ 差异真实
              │
Step 1  dump 边分数 → 扫阈值 → 画 P–APLS 前沿
        │
        ├─ 前沿穿过目标区域（P≥baseline 且 APLS≥baseline−0.1）
        │     └─→ 定阈值（val 上选），写入配置，收工，不重训
        │
        ├─ 逼近但 APLS 先崩
        │     ├─ 加"连通性保护"再扫一轮
        │     └─ 仍不行 ──→ 上门控（Step 2）
        │
        ├─ P 几乎不涨（AUC 低 / FP 高分）
        │     └─→ 上门控（Step 2）
        │
        └─ FP 集中在伪交叉点（与边长/投票数无关）
              └─→ 瓶颈在节点质量，"不换分割模型"成了硬上限
                    └─→ 回头动 ITSC/keypoint 阈值、NMS 半径
```

---

## 29. go / no-go 量化判据

| 检查点 | 通过条件 | 不通过时 |
|---|---|---|
| **G0 · 噪声底** | 3 个 seed 的 F1 标准差 < 0.2 | 先解决训练方差，再谈方法 |
| **G1 · 分数可分性** | 边分数 AUC ≥ 0.85 | 阈值路线作废，直接上门控 |
| **G2 · 前沿存在性** | 存在 t 使 `P ≥ baseline P` 且 `APLS ≥ baseline APLS − 0.1` | 转门控；若 FP 画像指向节点问题，则改分割侧 |
| **G3 · 阈值提升显著** | per-image 配对检验 p < 0.05 | 该"提升"不可写进论文 |
| **G4 · 门控有效性** | C 组相对 B 组：P 回收 ≥ 0.3 且 APLS 保持 ≥ +1.0 | 说明门控只是变相调阈值，需换信号 |
| **G5 · 两层对照** | E 组相对 C 组无显著提升 | 结论写成"增益来自邻域消息而非深度"，同样是有效结果 |

---

## 30. 排期（估计）

| 阶段 | 内容 | 工期 | 阻塞项 |
|---|---|---|---|
| W0 | 测量修正：收敛 scale、指标种子、per-image 检验 | 0.5–1 天 | 无 |
| W1 | dump 边分数 + 重建脚本 | 1 天 | 无 |
| W2 | 粗扫（5+5 图，6 个阈值）+ 误差分解 | 1–2 天 | 指标管线机时 |
| W3 | 全量验证 1–2 个阈值点 + 连通性保护 | 1–2 天 | W2 结论 |
| W4 | 门控实现 + 重训（City 170 epoch / SpaceNet 510 epoch） | 3–5 天 | GPU |
| W5 | 两层对照重训 | 3–5 天 | GPU，可与 W4 并行 |

**关键路径**：W0 → W1 → W2。若 W2 已找到可行阈值，W4/W5 可整体取消。

---

## 31. 风险台账

| 风险 | 触发信号 | 影响 | 缓解 |
|---|---|---|---|
| 表格差异本是噪声 | 三 seed 标准差 > 0.3 | 全部结论失效 | W0 先做 |
| 指标随机性掩盖效应 | 同图重复评估 P 漂 > 0.2 | 曲线不可读 | 固定 `random.seed`，重复取均值 |
| 阈值在测试集上过拟合 | 提升只出现在 test tile | 审稿被质疑 | 9 个 val tile 选阈值 |
| 连通性保护回填了伪边 | 回填边 TP 率低 | P 回升被吃掉 | 先小样本验证回填边的 TP 率 |
| 门控训练/推理分布不一致 | 训练指标好、测试平 | 主实验失败 | 训练时加节点扰动/边丢弃 |
| 门控与 line 特征冗余 | 门控权重近似常数 | 无增益 | 门控只用低维统计量 |
| 两层过平滑 | 两层 P/R 同时下降 | 对照无意义 | 独立 scale + 减小第一层半径 |
| 显存不足（提前算 line 特征） | OOM | 实现受阻 | 沿线只取 8 个采样点而非密集 150 维 |

---

## 32. 各结果对应的论文写法

| 实验结果 | 可写的结论 | 强度 |
|---|---|---|
| 阈值即达标 | "GraphSAGE 带来的 P 损失可通过校准阈值消除，各数据集需独立阈值" | 中（工程性） |
| 阈值 + 投票数过滤达标 | "跨 patch 投票一致性是独立于模型分数的置信信号" | 中高 |
| 阈值 + 连通性保护达标 | "APLS 的收益来自少数桥接边，可与边级精度解耦" | 高（有洞察） |
| 门控达标 | "无差别邻域平滑是伪边主因；边权门控可定向保留桥接" | 高（方法性） |
| 二层无提升 | "增益来自邻域消息的存在性而非深度，单层已足够" | 中（消融完整） |
| 全部失败但定位到节点 | "瓶颈在关键点质量而非连边打分" | 高（负结果也有价值） |

---

## 33. 代码位置速查

| 主题 | 位置 |
|---|---|
| SAM 编码器构造 | [model.py:530-601](../model.py#L530-L601) |
| SAM 权重加载 / pos_embed 插值 | [model.py:716-779](../model.py#L716-L779) |
| 分割头（naive decoder） | [model.py:625-637](../model.py#L625-L637) |
| TopoNet 主体 | [model.py:326-480](../model.py#L326-L480) |
| GraphSAGE 残差注入点 | [model.py:399-402](../model.py#L399-L402) |
| GraphSAGE 实现 | [graphsage.py:6-57](../graphsage.py#L6-L57) |
| 推理侧 TopoNet | [modelinfer.py:219-262](../modelinfer.py#L219-L262) |
| 候选边 KNN（推理） | [inferencer.py:199-218](../inferencer.py#L199-L218) |
| 候选边 KNN（训练） | [dataset.py:445-447](../dataset.py#L445-L447) |
| 阈值剪枝点 | [inferencer.py:274-280](../inferencer.py#L274-L280) |
| TOPO 指标 | [cityscale_metrics/topo.py](../cityscale_metrics/topo.py) |
| APLS 指标 | [cityscale_metrics/apls.py](../cityscale_metrics/apls.py) |
| 数据划分（含 val） | [dataset.py:59-103](../dataset.py#L59-L103) |

---

*本文档由 `docs/` 下 01–06 分册合并生成；分册保留原样，便于单独引用。*
