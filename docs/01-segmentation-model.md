# 01 · 分割部分的模型与权重

> 回答：本项目分割部分用的是什么模型？哪份权重？什么时候发表？GitHub 在哪？

---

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

## 2. 代码里的证据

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

- 读取 `config.SAM_CKPT_PATH`（[model.py:719-L720](../model.py#L719-L720)）
- **位置编码重采样**：SAM 原生输入是 1024，本项目输入是 512（City）或 256（SpaceNet），因此对 `image_encoder.pos_embed` 做双线性插值、对全局注意力层的 `rel_pos` 做相应缩放（[model.py:749-L779](../model.py#L749-L779)），注释标明这套做法"Coped from SAMed"
- 按 `name + shape` 双重匹配做 `strict=False` 加载（[model.py:732-L747](../model.py#L732-L747)）

### 2.4 分割头（重要）

**SAM 只提供编码器，不提供最终分割结果。** 默认配置 `USE_SAM_DECODER: False`：

- **不使用** SAM 的 `MaskDecoder` / `PromptEncoder`；`prompt_encoder` 即使构造出来也只用来产生空 embedding，且参数被冻结（[model.py:602-L612](../model.py#L602-L612)）
- 实际分割头是 4 层 `ConvTranspose2d` 的 naive decoder，输出 **2 通道**（关键点 + 道路 mask）（[model.py:625-L637](../model.py#L625-L637)）
- 若把 `USE_SAM_DECODER` 打开，才启用 SAM 原生 `MaskDecoder`（`num_multimask_outputs=3`，[model.py:613-L624](../model.py#L613-L624)）

因此准确表述应为：**"以 SAM ViT-B 预训练权重初始化的视觉编码器 + 自行训练的轻量分割解码器"**，而不是"用 SAM 做分割"。

---

## 3. 另一个分支：不用 SAM 时的权重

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

---

## 5. 一句话总结

> 分割部分 = **2023-04-05 发布的 SAM ViT-B**（`facebookresearch/segment-anything`，权重 `sam_vit_b_01ec64.pth`）作为预训练编码器 + SAM-Road++（2024-11-23，`earth-insights/samroadplus`）自行训练的解码器。
