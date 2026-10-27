# 03 · 开始新实验前必须修的三个测量问题

> 这三条不解决，后面所有 P–APLS 前沿曲线都不可信。预计半天可全部完成。

---

## 问题 1：`gnn_res_scale` 是可训练参数，不是常数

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

> 如果想把它变成干净的消融变量，可以改成 `requires_grad=False` 的 buffer，或加一个开关 `GRAPHSAGE_SCALE_TRAINABLE`，让"固定 scale"和"可学 scale"两种设置都能跑。

---

## 问题 2：TOPO 指标内部有随机性，且分母会随阈值变化

### 2.1 随机抽样，没有固定种子

**证据：** [topo/topo.py:611](../cityscale_metrics/topo/topo.py#L611)

```python
nid = random.choice(candidateNode.keys())
```

代码中未见任何 `random.seed(...)`。TOPO 的 P/R 是在**随机抽取的候选节点**上做随机游走匹配得到的，意味着：

- 同一份预测图，重复评估会得到不同的 P/R
- 0.1–0.3 个点的差异可能纯属指标噪声

**要做的事：** 在评估脚本入口固定 `random.seed(0)`；或同一份图重复评估 3–5 次取均值与标准差，报告噪声底。

### 2.2 分母（采样总体）随预测图变化

`candidateNode` 只收录**出现在边里的节点**（[topo/topo.py:601-602](../cityscale_metrics/topo/topo.py#L601-L602)）：

```python
candidateNode[n1] = 1
candidateNode[n2] = 1
```

后果：**提高连边阈值 → 边变少 → 有边的节点变少 → 被抽样的节点总体改变**。P 的上升里会有一部分来自"分母里少了一批差节点"，而不是真实质量提升。

**要做的事：** 在报告阈值扫描结果时，同时记录 `len(candidateNode)` / 抽样节点数，证明 P 的提升不是纯粹的总体变化；或者实现"固定锚点"版本（用同一批锚点比较不同阈值）。

---

## 问题 3：阈值必须在 val 上选，不能在测试集上选

**现状：**

- 代码里**有** val 划分：City-Scale 的 `x % 20 == 18` 共 9 个 tile（[dataset.py:97-99](../dataset.py#L97-L99)）
- 但 TOPO 评估脚本**硬编码**了 27 个 tile：`8, 9, 19, 28, 29, 39, ...`（[topo/main.py:75-103](../cityscale_metrics/topo/main.py#L75-L103)），正好是 test 集（`x%10==9` ∪ `x%20==8`）
- `TOPO_THRESHOLD`（City 0.4834 / SpaceNet 0.5225）来源不明
- `compute_threshold/compute_best_threshold.py` **只覆盖 mask 的 kp / road 阈值**（uint8 直方图扫 F1），**没有 topo 阈值的调参脚本**

**风险：** 你接下来要"提阈值涨 P"。如果这个阈值是在这 27 个测试 tile 上挑的，"涨 P"立刻会被审稿人质疑成测试集过拟合。

**要做的事：**
1. 把 9 个 val tile 接进 TOPO / APLS 评估管线，形成 **val 选阈值 → test 只评一次** 的流程。
2. 若时间紧，至少把 27 个 test tile 随机劈成两半（选阈值用 A，报结果用 B），并在论文里说明。

---

## 补充：几乎免费的可信度提升

`topo.json` 与 `apls.json` 里已经存了 **per-image** 的 P/R/APLS 列表（[topo.py:32-39](../cityscale_metrics/topo.py#L32-L39)、[apls.py:37-38](../cityscale_metrics/apls.py#L37-L38)）。基于它们可以做：

- **配对检验**：同一批图像上 baseline vs 新方法，Wilcoxon signed-rank 检验
- **Bootstrap CI**：对 per-image 值重采样 1000 次，给出均值差的 95% 置信区间
- **效应量**：报告 win/tie/loss 图像数，比单点均值更直观

这套分析不需要重训、不需要重跑模型，**半小时内就能给出"现有 +1.43 APLS 到底显不显著"的答案**。强烈建议作为这一轮的第一步。

---

## 检查清单

- [ ] 读出三个 checkpoint 的 `gnn_res_scale` 最终值
- [ ] 评估脚本固定 `random.seed`，或重复 3 次取均值±std
- [ ] 记录每次评估的候选节点数
- [ ] 建立 val 选阈值的流程（9 个 val tile）
- [ ] 用 per-image 列表做配对检验 + bootstrap CI
- [ ] 确认现有 `TOPO_THRESHOLD` 当初是在哪个集合上定的
