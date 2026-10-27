# 04 · 连边阈值诊断：实施方案

> 目标不是"画一条曲线"，而是回答一个决策问题：
> **是否存在阈值 t，使得 P ≥ baseline P 且 APLS ≥ baseline APLS（允许 −0.1 容差）？**
> 若存在 → 直接改配置，**不用重训**；若不存在 → 进入 [05 篇](05-graphsage-edge-gating.md) 的门控路线。

---

## 0. 为什么这件事值得先做

- **成本最低**：纯推理 + 离线扫描，不训练
- **信息量最大**：一次就能同时回答"阈值有没有用""FP 集中在哪""APLS 是结构性还是覆盖性"
- **可复用**：dump 出的边分数是后续门控实验的基础设施
- 有可能**直接免掉一次 170 epoch 的重训**

---

## 1. 现状：阈值在推理循环内部就剪掉了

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

## 2. Step 0：先 dump，再扫描（关键改造）

### 2.1 要存的东西

每条候选边一行：

| 字段 | 含义 | 来源 |
|---|---|---|
| `src`, `tgt` | 全局节点索引 | `idx_maps` 映射后（[inferencer.py:265-269](../inferencer.py#L265-L269)） |
| `score` | 跨 patch 平均后的连接概率 | `score_sum / edge_counts` |
| `count` | 投票数（被多少个 patch 覆盖） | `edge_counts` |
| `img_id` | 图像 / tile 编号 | `img_idx` |

### 2.2 改造方式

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

**收益**：GPU 只跑一次；之后每个阈值只花"重建图 + 指标"的时间。这是把诊断成本降一个数量级的关键.

### 2.3 采样策略

指标管线是外部的（TOPO 是 Python 实现，APLS 是 Go 编译产物），每个阈值都要跑全量图，很贵。建议：

1. **粗扫**：5 个 City tile + 5 张 SpaceNet，阈值 `{0.45, 0.50, 0.55, 0.60, 0.65, 0.70}`
2. 找前沿上最有希望的 1–2 个点
3. **全量**：只对这两个点跑完整测试集

---

## 3. Step 1：P–R–F1–APLS vs 阈值 前沿曲线

两个数据集**分开画**（机制不同，见 [02 篇](02-experiment-results.md)）。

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

## 4. Step 2：误差分解（诊断的真正价值）

单纯看曲线不够，必须知道 **FP 长什么样**。四张图/表：

### 4.1 分数可分性

把候选边按 GT 标签分组，画 score 直方图，算 **AUC**。

- AUC ≳ 0.90 → 阈值有空间
- AUC ≲ 0.80 → 别再调阈值，分数没有区分力

### 4.2 边集合 diff（baseline vs scale=0.15）

固定同一阈值，比较两份预测的边集合：

| 类别 | 含义 | 关注点 |
|---|---|---|
| TP → FN | 原来的真边被丢了 | 不该发生，若多说明 GNN 有害 |
| FP → TP | 伪边被修正 | 这是 GraphSAGE 的正面贡献 |
| 新增 TP | 新补的真边 | **APLS 增益主要来自这里？** |
| 新增 FP | 新增的伪边 | **P 损失主要来自这里？** |

若"新增 TP"数量很小但都是长边 → 印证"少量关键桥接边"假设。

### 4.3 FP 的分桶画像

对每个 FP 统计：

- **边长**（`||tgt - src||`）
- **两端度数**
- **投票数 `count`**
- **是否跨 patch 边界**

预期（待验证）：FP 集中在**短边 + count=1 + 位于 patch 边界**。若是，则 5.1 的三个杠杆都能直接打到。

### 4.4 删边后的连通性变化

对每个阈值，统计：

- 连通分量数变化
- 被切断的 GT 真边数
- 最大连通分量占比

这一项直接解释 **APLS 掉多少**：APLS 是路径指标，断连的惩罚远大于多余边的惩罚。

---

## 5. Step 3：三个"免重训"的精度杠杆

按性价比排序，全部可以复用 Step 0 的 dump。

### 5.1 投票数过滤（最便宜，先试这个）

`count == 1` 的边只有单个 patch 支持，是天然的"低置信"信号，而且**独立于模型分数**（[inferencer.py:272-273](../inferencer.py#L272-L273) 已经在累加这个量，只是没用）。

```python
keep = (score > t) & (count >= min_count)   # min_count ∈ {1, 2, 3}
```

通常能白捡一部分 precision，且因为只剪"孤立证据"的边，对 APLS 伤害小。

### 5.2 长度感知阈值

长边要求更高分：

```python
thr = t0 + alpha * edge_length   # 或分段阈值
```

物理上合理：长边更可能是伪桥接；而真桥接通常有沿线 mask 证据支撑（`extendline` 已经在算）。

### 5.3 连通性保护（保 APLS 的关键）

剪边后若某连通分量被切断，回填该分量内分数最高的那条边；或做 MST 式补齐。

> **这是"提阈值保 APLS"能否成立的配套条件。** 没有它，APLS 大概率守不住；有了它，才可能实现"剪掉大量伪边、只保留少数关键边"。

注意：连接性保护会略微降低 P（回填的边可能是 FP），需要和阈值一起调。建议先在小样本上验证"回填边的 TP 率"。

---

## 6. Step 4：自适应阈值的可选探索

若全局阈值效果一般，可试：

- **per-image 分位数阈值**：每张图保留分数最高的 top-k% 边。图像间分数分布差异大时有效。
- **per-image z-score 阈值**：按图内均值/方差归一化后再卡。

两者都可以在 dump 上离线试，零额外成本。

---

## 7. 交付物清单

- [ ] `*_edges.npz`：全量候选边分数（一次推理的产物）
- [ ] `rebuild_and_eval.py`：任意阈值重建 + 调指标管线的脚本
- [ ] 图 1：City / SpaceNet 的 P–APLS 前沿（含目标区域矩形）
- [ ] 图 2：score 按 GT 标签的直方图 + AUC
- [ ] 表 1：baseline vs scale=0.15 的边集合 diff 四象限计数
- [ ] 图 3：FP 在"边长 × 投票数"上的热力图
- [ ] 图 4：阈值 vs 连通分量数 / 被切断真边数
- [ ] 结论：是否存在可行阈值点 + 若不存在，FP 画像指向哪条路线

---

## 8. 常见坑

1. **不要在测试集上挑阈值**：用 9 个 val tile（见 [03 篇](03-measurement-validation.md)）。
2. **有向 vs 无向**：`edge_scores` 的 key 是 `(src, tgt)`，KNN 会同时产生 `(i,j)` 和 `(j,i)`，两侧各自累计。重建图时注意不要因方向问题把投票数算成两倍而影响 `count` 阈值。
3. **概率断言**：`inferencer.py:271` 有 `assert 0.0 <= edge_score <= 1.0`，改动聚合逻辑时别破坏这个前提（NaN 会被替换成 −100.0，见 [inferencer.py:251-256](../inferencer.py#L251-L256)）。
4. **指标随机性**：TOPO 用 `random.choice` 无种子，同一份图重复评估会漂；扫阈值时务必固定种子，否则曲线上的抖动分不清是指标噪声还是真实效应。
