# 05 · 一层 GraphSAGE 边权门控（含两层对照）

> 前提：不改分割模型。因此节点质量固定，**所有变化都可归因于连边打分**——这个设计是自洽的。
> 本文回答：门控为什么对症、改哪里、信号从哪来、坑在哪、两层对照为什么不干净。

---

## 1. 现状：三个具体问题

### 1.1 消息传递对"候选邻居"等权平均，完全不看这条边像不像路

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

### 1.2 只更新了一侧

**证据：** [model.py:399-402](../model.py#L399-L402)

```python
if self.use_graphsage:
    point_features_o = point_features_o + self.gnn_res_scale * self.graphsage(
        point_features_o, pairs, pairs_valid
    )
```

残差只加在 `point_features_o`（原始点特征）上；而 tgt 侧用的是 `point_features`（mask 响应微调后的，[model.py:415-416](../model.py#L415-L416)）。

一层的情况下，GNN 信号只从"起点"侧进入 pair 特征——**不对称设计**。门控版本建议两侧都更新，或至少在消融里明确说明。

### 1.3 门控信号的时间顺序问题

现在是"先 GNN（399 行）→ 后算 line_features（423–424 行）"，而最自然的门控信号（沿线 mask 证据）是在后面才计算的。**要做门控必须先调换顺序。**

---

## 2. 为什么门控是对症的

GraphSAGE 的收益和损失来自同一个机制（邻域平滑）：

- 收益：让"本应相连"的节点特征趋同 → 补桥接
- 损失：让"本不应相连"的节点特征也趋同 → 造伪边

门控的本质是**给每条候选边一个权重**，只让"像路"的邻居传递消息：

```
m_i = Σ_j w_ij · feat_j / Σ_j w_ij        (w_ij ∈ (0,1]，边权)
```

如果门控学到的是"短边低权重、无 mask 证据低权重"，那它就能**定向压掉 1.1 里那批伪边**，同时保留桥接边的消息——这正是"回收 P 而不丢 APLS"所需的机制。

---

## 3. 门控信号：能用什么、不能用什么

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

## 4. 实现方案

### 4.1 `graphsage.py`：加权平均（约 5 行）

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

### 4.2 `model.py`：调换顺序

```
现在：feature_proj → GraphSAGE → gather pairs → extendline → pair_proj → Transformer → logits
改为：feature_proj → gather pairs → extendline → 门控 MLP → GraphSAGE(加权) → pair_proj → Transformer → logits
```

代价：`extendline` 在 GNN 之前对全部候选对计算一次（`B × N_samples × N_pairs` 条线段），显存和耗时都会上升。若吃紧，可只对"低维统计量"做采样（例如沿线段均匀取 8 个点，而不是 `n=15, m=20` 的密集采样）。

### 4.3 `modelinfer.py`：同步镜像

[modelinfer.py:219-222](../modelinfer.py#L219-L222) 与 [modelinfer.py:261-262](../modelinfer.py#L261-L262) 是推理侧对应实现，**必须一起改**，否则训练/推理行为不一致，checkpoint 直接失效。

### 4.4 checkpoint 兼容

新增参数（门控 MLP）会让 `strict=True` 加载失败。参考 [inferencer.py:301-319](../inferencer.py#L301-L319) 已有的兼容做法，加命名映射或用 `strict=False` + 显式报告缺失 key。

---

## 5. 主要风险：训练/推理的节点分布不一致

**训练时**：节点位置来自 **GT 图**的细分点（dataset 从 `graph_label_generators` 采样，[dataset.py:420-441](../dataset.py#L420-L441)），邻居图是"干净"的。

**推理时**：节点来自 **keypoint mask 的 NMS**（[inferencer.py:183-218](../inferencer.py#L183-L218)），包含伪节点，KNN 邻居里混入大量非道路邻居。

后果：**门控是在干净邻居分布上学的，却要在含噪分布上用**，阈值可能整体偏松或偏紧。

缓解：

1. 训练时对节点位置加扰动、随机丢弃一部分候选边（模拟推理的缺失/多余邻居）
2. 训练时按一定比例用"预测节点"构造邻居图（更彻底，但工程量大）
3. 至少在验证集上用**推理式节点**评估一次门控行为，确认没有系统性偏移

> 这条不处理，很可能出现"训练集指标很好、测试集无提升"的典型现象。

---

## 6. 两层 GraphSAGE 作为对照：不干净，但值得做

### 6.1 问题 1：同时改了深度和有效残差幅度

每层都乘同一个 `gnn_res_scale`，两层等于把残差量级也变了。要做干净对照，二选一：

- 两层用**独立**的 scale 初值
- 改成两个残差门：`g1 * msg1 + g2 * msg2`

### 6.2 问题 2：感受野接近 patch 尺度，容易过平滑

64px 半径的一跳 → 两跳约 128px，已接近 City 的 512 patch 的 1/4。TOPO 是局部随机游走匹配、APLS 是路径指标，**过平滑会把节点特征抹平**，收益可能被抵消。

### 6.3 问题 3：自环与 padding

padding 对是 `(src, src)` 自环、`valid=False`（[dataset.py:478-481](../dataset.py#L478-L481)）。二层时第二轮聚合仍要保证自环被 `valid` 掩掉，否则自环会在第二跳变成真实消息。

### 6.4 预期结果

很可能得到"两层不如一层"。**这其实是好消息**：说明增益来自"有没有邻域消息"，而不是模型容量，写论文时是个干净的消融结论。

---

## 7. 实验矩阵建议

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

## 8. 交付物

- [ ] `graphsage.py` 支持 `edge_w`（向后兼容）
- [ ] `model.py` / `modelinfer.py` 顺序调整 + 门控 MLP
- [ ] 训练日志里记录 `gnn_res_scale` 与门控权重的均值分布（诊断门控是否真的在"关小"短边）
- [ ] C/E 两组的重训结果 + per-image 配对检验
