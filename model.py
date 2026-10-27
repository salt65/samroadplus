import math
import torch
import wandb
import pprint
import vitdet
import numpy as np
import torchvision
import torch.nn.functional as F
import lightning.pytorch as pl
import os
from graphsage import GraphSAGE1Layer

from torch import nn
from functools import partial
from torchmetrics.classification import (
    BinaryJaccardIndex,
    F1Score,
    BinaryPrecisionRecallCurve,
)
from segment_anything.modeling.common import LayerNorm2d
from segment_anything.modeling.transformer import TwoWayTransformer
from segment_anything.modeling.mask_decoder import MaskDecoder
from segment_anything.modeling.image_encoder import ImageEncoderViT
from segment_anything.modeling.prompt_encoder import PromptEncoder

# import copy
# import matplotlib.pyplot as plt
# from torchmetrics.classification import MulticlassJaccardIndex


def find_highest_mask_point(x, y, mask, device="cuda"):
    """
    在给定点 (x, y) 附近搜索 mask 响应最高的位置。

    参数:
        x, y: 原始采样点坐标。
        mask: 形状近似为 [C, H, W] 的 mask 分数图，当前会叠加前两个通道的分数。
        device: 搜索过程使用的 torch 设备。

    返回:
        (x_final, y_final): 半径范围内 mask 分数最高的坐标；如果没有候选点则返回原坐标。
    """
    """
    在给定坐标 (x, y) 周围寻找 mask（掩码）值最高的位置的函数

    参数:
        x (int 或 float): 基准 x 坐标
        y (int 或 float): 基准 y 坐标
        mask (Tensor): 维度为 [C, H, W] 的掩码张量
        device (str): torch 设备

    返回:
        (int, int): 具有最高 mask 值的坐标 (x_final, y_final)
    """
    # 获取 mask 的形状
    H, W, D = mask.shape

    # 限制 x、y 坐标，使用 clamp 防止超出图像范围
    x = torch.clamp(x, 0, W)
    y = torch.clamp(y, 0, D)
    x = int(x)
    y = int(y)

    # 注意：为什么是 2？论文里说的是 8
    radius = torch.tensor(2)  # 在半径 2 个像素范围内搜索

    # 设置坐标范围，只在半径范围内搜索
    x_min = max(0, x - radius)
    x_max = min(W, x + radius)
    y_min = max(0, y - radius)
    y_max = min(D, y + radius)

    # 提取搜索范围内的 mask 区域，并分配到指定 device
    mask_region = mask[:, x_min:x_max, y_min:y_max].to(device)

    # 生成 x、y 坐标的 meshgrid
    x_coords = (
        torch.arange(x_min, x_max, device=device)
        .view(-1, 1)
        .expand(x_max - x_min, y_max - y_min)
    )
    y_coords = (
        torch.arange(y_min, y_max, device=device)
        .view(1, -1)
        .expand(x_max - x_min, y_max - y_min)
    )

    # 计算到基准点的距离，使用欧几里得距离
    distances = torch.sqrt((x_coords - x) ** 2 + (y_coords - y) ** 2)

    # 只使用指定半径内的掩码
    within_radius = (distances <= radius).to(device)

    # 计算两个通道的 mask 总分，并应用半径过滤
    mask_scores = mask_region[1] * within_radius + mask_region[0] * within_radius

    # 当 mask score 存在时
    if mask_scores.numel() > 0:
        mask_max = torch.max(mask_scores)  # 查找最大值
        max_pos = torch.nonzero(mask_scores == mask_max)  # 提取最大值所在的位置
        if len(max_pos) > 0:
            x_final = max_pos[0][0] + x_min  # 因为 mask_region 是提取出的局部区域
            y_final = max_pos[0][1] + y_min  # 所以加上 x、y 的最小值
        else:
            x_final, y_final = x, y
    else:
        x_final, y_final = x, y  # 如果没有，则保持原位置

    return x_final, y_final


def extract_point(x1, y1, x2, y2, image, num_points):
    """
    在两点之间均匀插值采样，并生成用于取特征的邻近坐标。

    参数:
        x1, y1: 起点坐标张量。
        x2, y2: 终点坐标张量。
        image: 图像或特征图张量，用于确定坐标边界。
        num_points: 在线段上均匀采样的基础点数。

    返回:
        (x_final, y_final): 采样坐标。函数会额外拼接 (x, y+1) 与 (x+1, y)，
        因此最后一个维度长度是 num_points 的 3 倍。
    """
    """
    在两点 (x1, y1)、(x2, y2) 之间均匀采样 num_points 个点，
    并提取图像内的坐标的函数

    参数:
        x1, y1: 起点坐标，Tensor
        x2, y2: 终点坐标，Tensor
        image: 图像张量，至少为 2D，例如 [B, D, H, W] 或 [C, H, W]
        num_points: 要提取的点的数量

    返回:
        x_final, y_final: 每个点的 x、y 坐标 Tensor
    """
    H, W = image.shape[-2:]  # 提取图像的高度和宽度

    # 在 0 到 1 的区间内生成 num_points 个均匀分布的值，用作采样因子
    x_values = (
        torch.linspace(0, 1, steps=num_points)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(image.device)
    )
    y_values = (
        torch.linspace(0, 1, steps=num_points)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(image.device)
    )

    # 对每个坐标从 (x1, y1) 到 (x2, y2) 进行区间线性插值
    x_interp = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * x_values
    y_interp = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * y_values

    # # 使用 clamp 防止超出图像范围，并转换为整数类型
    x_interp = torch.clamp(x_interp.long(), min=0, max=W - 1)
    y_interp = torch.clamp(y_interp.long(), min=0, max=H - 1)

    # 为了实现更丰富的采样，也生成 x、y 坐标加 1 的情况
    x_plus_1 = torch.clamp(x_interp + 1, max=W - 1)
    y_plus_1 = torch.clamp(y_interp + 1, max=H - 1)

    # 返回三种坐标组合 (x, y)、(x, y + 1)、(x + 1, y)，用于提取 feature
    x_final = torch.cat([x_interp, x_interp, x_plus_1], dim=-1)
    y_final = torch.cat([y_interp, y_plus_1, y_interp], dim=-1)

    return (x_final, y_final)  # 返回采样坐标


def extendline(points1, points2, image):
    """
    沿着每对点构成的线段采样 road mask/特征值，并在线段两端向外延长后一起采样。

    参数:
        points1: [B, N, 2]，每条候选边的起点坐标。
        points2: [B, N, 2]，每条候选边的终点坐标。
        image: [B, H, W] 或类似形状的图像/特征图。

    返回:
        features: [B, N, 150]，由起点外延段、中间线段、终点外延段的采样值拼接得到。

    作用:
        TopoNet 用这些线段上的 mask 响应作为候选连接边的几何/道路证据。
    """
    """
    对于两组点集(points1, points2)，在以每一对点为两端并向外延长后的线段上采样像素值
    以 batch 为单位进行处理，并提取线段内外多个位置的特征(feature)

    参数:
        points1 (Tensor): [B, N, 2] 起点坐标集合，格式为 (x, y)
        points2 (Tensor): [B, N, 2] 终点坐标集合，格式为 (x, y)
        image (Tensor): [B, ... H, W]，至少为二维，输入图像（或 feature map）

    返回:
        features (Tensor): [B, N, 总采样数, ...] 延长线上的采样坐标对应的图像值或特征向量

    处理流程:
    1. 将两点 A、B 之间的线向两侧各延长 extend_length（8 个像素）
    2. 将延长后的两个点（extended_A、extended_B）与原始点（A、B）划分为三个区间并分别提取
       · [extended_A ~ A]、[A ~ B]、[extended_B ~ B]
    3. 使用提取出的坐标从图像（feature map）中取值，并将其全部拼接后返回
    """
    B, N, _ = points1.shape  # B: 批大小, N: 点对数量
    H, W = image.shape[-2:]  # 图像高度、宽度
    height, width = H, W
    extend_length = 8  # 延长像素数

    batch_A = points1
    batch_B = points2

    # 方向向量 (B, N, 2)
    directions = batch_B - batch_A

    # 计算每条线段的长度(norm)，将 0 替换为极小值
    lengths = torch.norm(directions, dim=2, keepdim=True)
    lengths = lengths.masked_fill(lengths == 0, 1e-8)
    directions_norm = directions / lengths  # 归一化后的方向向量

    # 延长线段两端（两侧各延长 extend_length）
    extended_A = batch_A - directions_norm * extend_length
    extended_B = batch_B + directions_norm * extend_length

    # 将浮点坐标四舍五入为整数
    extended_A = torch.round(extended_A).long()
    extended_B = torch.round(extended_B).long()

    # 限制在图像范围内
    extended_A[:, 0] = extended_A[:, 0].clamp(0, width - 1)
    extended_A[:, 1] = extended_A[:, 1].clamp(0, height - 1)
    extended_B[:, 0] = extended_B[:, 0].clamp(0, width - 1)
    extended_B[:, 1] = extended_B[:, 1].clamp(0, height - 1)

    # 从延长坐标和原始点中分别拆分 x、y
    extend_x1, extend_y1 = extended_A[..., 0], extended_A[..., 1]
    extend_x2, extend_y2 = extended_B[..., 0], extended_B[..., 1]

    x1, y1 = points1[..., 0], points1[..., 1]
    x2, y2 = points2[..., 0], points2[..., 1]

    # 1. 从延长区间(extended_A ~ A)中提取 num_points=15 个均匀采样点
    x_final_1, y_final_1 = extract_point(
        extend_x1, extend_y1, x1, y1, image, num_points=15
    )
    # 2. 从两点(A ~ B)之间提取 num_points=20 个均匀采样点
    x_final, y_final = extract_point(x1, y1, x2, y2, image, num_points=20)
    # 3. 从延长区间(extended_B ~ B)中提取 num_points=15 个均匀采样点
    x_final_2, y_final_2 = extract_point(
        extend_x2, extend_y2, x2, y2, image, num_points=15
    )

    # np.arange(B): 用作批次索引，并按坐标提取图像值
    features1 = image[np.arange(B)[:, None, None], x_final_1, y_final_1]  # 延长区间1
    features = image[np.arange(B)[:, None, None], x_final, y_final]  # 区间(AB)
    features2 = image[np.arange(B)[:, None, None], x_final_2, y_final_2]  # 延长区间2

    # 将三个区间的采样结果沿 feature/channel 维度（axis=2）拼接
    # 这里拼接的是对应坐标值上的点特征，而不是坐标本身，因此 dim=2
    features = torch.concat([features1, features, features2], dim=2)

    return features


class BilinearSampler(nn.Module):
    def __init__(self, config):
        """保存配置，后续用 PATCH_SIZE 将像素坐标归一化到 grid_sample 需要的范围。"""
        super(BilinearSampler, self).__init__()
        self.config = config

    def forward(self, feature_maps, sample_points, mask_scores):
        """
        根据图节点坐标从 image embedding 中双线性采样节点特征。

        参数:
            feature_maps: [B, D, H, W]，图像编码器输出的特征图。
            sample_points: [B, N_points, 2]，原始图节点坐标，格式为 (x, y)。
            mask_scores: [B, C, H, W]，mask 概率图，用于把目标点微调到附近响应最高处。

        返回:
            sampled_features_target: 微调后目标点对应的特征。
            point: 微调后的目标点坐标。
            sampled_features_source: 原始点对应的特征。
        """
        B, D, H, W = feature_maps.shape  # [16, 256, H, W]
        batch_size, N_points, _ = sample_points.shape

        target_new_points = torch.zeros_like(sample_points).cuda()
        for batch_index in range(batch_size):
            for point_index in range(N_points):
                x, y = sample_points[batch_index, point_index]
                if (x.item(), y.item()) == (0, 0):
                    target_new_points[batch_index, point_index] = torch.tensor([x, y])
                else:
                    current_mask = mask_scores[batch_index]  # torch.Size([2, H, W]
                    x_new, y_new = find_highest_mask_point(x, y, current_mask)
                    target_new_points[batch_index, point_index] = torch.tensor(
                        [x_new, y_new], dtype=torch.float32
                    )
        point = target_new_points

        # Target Node Feature
        # 归一化到 [-1, 1]
        target_new_points = (target_new_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        target_new_points = target_new_points.unsqueeze(2)  # [B, N_points, 1, 2]
        sampled_features = F.grid_sample(  # output -> [B, D, N_points, 1]
            feature_maps, target_new_points, mode="bilinear", align_corners=False
        )
        sampled_features_target = sampled_features.squeeze(dim=-1).permute(
            0, 2, 1
        )  # [B, N_points, D]

        # Source Node Feature
        sample_points = (sample_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        sample_points = sample_points.unsqueeze(2)
        sampled_features_o = F.grid_sample(
            feature_maps, sample_points, mode="bilinear", align_corners=False
        )
        sampled_features_source = sampled_features_o.squeeze(dim=-1).permute(0, 2, 1)

        return sampled_features_target, point, sampled_features_source


class TopoNet(nn.Module):
    def __init__(self, config, feature_dim):  # 256
        """初始化拓扑预测网络，用于判断候选点对之间是否存在道路连接。"""
        super(TopoNet, self).__init__()
        self.config = config
        self.hidden_dim = 128
        self.heads = 4
        self.num_attn_layers = 3
        self.feature_proj = nn.Linear(feature_dim, self.hidden_dim)  # in 256, out 128
        #加入GNN测试
        self.use_graphsage = getattr(self.config, "USE_GRAPHSAGE", False)
        if self.use_graphsage:
            self.graphsage = GraphSAGE1Layer(self.hidden_dim)
            self.gnn_res_scale = nn.Parameter(torch.tensor(self.config.GRAPHSAGE_RES_SCALE))

        # 152 来自 extendline 中 n=15、m=20 的设置 -> extract_point 中为 3 倍数
        # 15 * 2 * 3 + 20 * 3 = 150, offset_x 维度为 2
        self.pair_proj = nn.Linear(2 * self.hidden_dim + 152, self.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim,
            dropout=0.1,
            activation="relu",
            batch_first=True,
        )

        # Stack the Transformer Encoder Layers
        if self.config.TOPONET_VERSION != "no_transformer":
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=self.num_attn_layers
            )
        self.output_proj = nn.Linear(self.hidden_dim, 1)

    def forward(
        self,
        points,
        point_features,
        graph_points,
        point_features_o,
        pairs,
        pairs_valid,
        mask_scores,
    ):
        """
        对候选点对进行拓扑连接预测。

        参数:
            points: [B, N_points, 2]，经过 mask 响应微调后的目标点坐标。
            point_features: [B, N_points, D]，目标点特征。
            graph_points: [B, N_points, 2]，原始图节点坐标。
            point_features_o: [B, N_points, D]，原始图节点特征。
            pairs: [B, N_samples, N_pairs, 2]，候选边的起止点索引。
            pairs_valid: [B, N_samples, N_pairs]，标记候选边是否有效，padding 会被忽略。
            mask_scores: [B, C, H, W]，分割 mask 分数，用于抽取线段上的道路证据。

        返回:
            logits: 未经过 sigmoid 的连接分数。
            scores: sigmoid 后的连接概率。
        """
        # points: [B, N_points, 2]
        # point_features: [B, N_points, D]
        # pairs: [B, N_samples, N_pairs, 2]
        # pairs_valid: [B, N_samples, N_pairs]
        # mask scores:[B, 3, 512, 512]  # was 2
        B, _, H, W = mask_scores.shape

        # 转换为设定维度 -> 便于后续比较/组合 (Convert to setting dimension -> Easy to compare/combine later)
        point_features = F.relu(self.feature_proj(point_features))
        point_features_o = F.relu(self.feature_proj(point_features_o))

        #GNN测试
        if self.use_graphsage:
            point_features_o = point_features_o + self.gnn_res_scale * self.graphsage(
                point_features_o, pairs, pairs_valid
            )

        # gathers pairs
        batch_size, n_samples, n_pairs, _ = pairs.shape
        pairs = pairs.view(batch_size, -1, 2)  # [B, N_samples * N_pairs, 2]
        batch_indices = (
            torch.arange(batch_size, device=pairs.device)
            .view(-1, 1)
            .expand(-1, n_samples * n_pairs)
        )

        # Use advanced indexing to fetch the corresponding feature vectors
        # [B, N_samples * N_pairs, D]
        src_features = point_features_o[batch_indices, pairs[:, :, 0]]  # 起始节点 (Departure Node)
        tgt_features = point_features[batch_indices, pairs[:, :, 1]]  # 目标节点 (arrival node)

        # [B, N_samples * N_pairs, 2] 坐标值
        src_points = graph_points[batch_indices, pairs[:, :, 0]]
        tgt_points = points[batch_indices, pairs[:, :, 1]]

        _, N, _ = tgt_points.shape
        mask_road_dim = mask_scores[:, 1, :, :]
        line_features = extendline(src_points, tgt_points, mask_road_dim)  # [B, N, 150]
        offset_x = tgt_points - src_points  # 相对位置向量 (relative position vector)

        ##ablation study
        # [B, N_samples * N_pairs, 2D + 2]
        if self.config.TOPONET_VERSION == "no_tgt_features":
            pair_features = torch.concat(
                [src_features, torch.zeros_like(tgt_features), offset_x], dim=2
            )
        if self.config.TOPONET_VERSION == "no_offset":
            pair_features = torch.concat(
                [src_features, tgt_features, torch.zeros_like(offset_x)], dim=2
            )
        else:
            # pair_features = torch.concat([line_features,offset_x], dim=2)
            pair_features = torch.concat(
                [src_features, tgt_features, line_features, offset_x], dim=2
            )

        # in [B, N, 2 * 128 + 152], out -> [B, N, 128]
        pair_features = F.relu(self.pair_proj(pair_features))
        #pair_features = torch.concat([pair_features,line_features,offset_x], dim=2)
        # attn applies within each local graph sample
        pair_features = pair_features.view(batch_size * n_samples, n_pairs, -1)
        # valid->not a padding
        pairs_valid = pairs_valid.view(batch_size * n_samples, n_pairs)

        # [B * N_samples, 1]
        #### flips mask for all-invalid pairs to prevent NaN
        # 通过 sum 检查是否存在有效 pair (To check if there is a valid pair, sum)
        # 与 0 比较生成 bool Tensor；若为 True，则该行所有 pair 都 invalid
        # (Create a bool tensor by comparing it to 0. If it is True, the row contains all invalid pairs.)
        all_invalid_pair_mask = torch.eq(torch.sum(pairs_valid, dim=-1), 0).unsqueeze(
            -1
        )

        # 将所有 pair 都 invalid 的行元素改为 valid -> 防止 Transformer 运算中出现 NaN
        # (Change all pairs of invalid row elements to valid -> Prevent Nan values in Transformer operations)
        pairs_valid = torch.logical_or(pairs_valid, all_invalid_pair_mask)
        padding_mask = (
            ~pairs_valid
        )  # bool 取反，True -> valid，False -> padding，即忽略

        ## ablation study
        if self.config.TOPONET_VERSION != "no_transformer":
            pair_features = self.transformer_encoder(
                pair_features, src_key_padding_mask=padding_mask
            )

        ## Seems like at inference time, the returned n_pairs heres might be less - it's the
        # max num of valid pairs across all samples in the batch
        _, n_pairs, _ = pair_features.shape
        pair_features = pair_features.view(batch_size, n_samples, n_pairs, -1)
        # [B, N_samples, N_pairs, 1]
        logits = self.output_proj(pair_features)
        scores = torch.sigmoid(logits)
        return logits, scores


class _LoRA_qkv(nn.Module):
    """In Sam it is implemented as
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    """

    def __init__(
        self,
        qkv: nn.Module,
        linear_a_q: nn.Module,
        linear_b_q: nn.Module,
        linear_a_v: nn.Module,
        linear_b_v: nn.Module,
    ):
        """用 LoRA 低秩分支包装 SAM attention 中的 qkv 线性层，只增强 q 和 v。"""
        super().__init__()
        # self.qkv = qkv
        self.weight = qkv.weight
        self.bias = qkv.bias
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features
        self.w_identity = torch.eye(qkv.in_features)

    def forward(self, x):
        """
        计算原始 qkv，并把 LoRA 分支产生的增量加到 query 和 value 通道。

        参数:
            x: attention 输入特征。

        返回:
            qkv: 注入 LoRA 增量后的 qkv 张量。
        """
        # qkv = self.qkv(x)  # B,N,N,3*org_C
        qkv = F.linear(x, self.weight, self.bias)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim :] += new_v
        return qkv


class SAMRoadplus(pl.LightningModule):
    """SAMRoadplus 主模型：同时预测关键点/道路 mask 和局部道路拓扑连接。"""

    def __init__(self, config):
        """
        初始化完整 LightningModule。

        主要组件:
            image_encoder: SAM ViT 或 vitdet 编码器。
            mask_decoder/map_decoder: 输出关键点与道路的分割 logits。
            bilinear_sampler: 从 image embedding 中采样图节点特征。
            topo_net: 根据节点特征和线段 mask 证据预测拓扑连接。
            losses/metrics: 训练、验证、测试阶段使用的损失函数和指标。
        """
        super().__init__()
        self.config = config
        assert config.SAM_VERSION in {"vit_b", "vit_l", "vit_h"}
        if config.SAM_VERSION == "vit_b":
            ### SAM config (B)
            encoder_embed_dim = 768
            encoder_depth = 12
            encoder_num_heads = 12
            encoder_global_attn_indexes = [2, 5, 8, 11]
        elif config.SAM_VERSION == "vit_l":
            ### SAM config (L)
            encoder_embed_dim = 1024
            encoder_depth = 24
            encoder_num_heads = 16
            encoder_global_attn_indexes = [5, 11, 17, 23]
        elif config.SAM_VERSION == "vit_h":
            ### SAM config (H)
            encoder_embed_dim = 1280
            encoder_depth = 32
            encoder_num_heads = 16
            encoder_global_attn_indexes = [7, 15, 23, 31]

        prompt_embed_dim = 256
        # SAM default is 1024
        image_size = config.PATCH_SIZE
        self.image_size = image_size
        vit_patch_size = 16
        image_embedding_size = image_size // vit_patch_size
        encoder_output_dim = prompt_embed_dim

        self.register_buffer(  # SAM 论文中为适配基于 ImageNet 的 ViT 模型而使用的值 (Values used in the SAM paper to fit the ImageNet-based ViT model)
            "pixel_mean", torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1), False
        )
        self.register_buffer(  # 训练时不计算梯度，自动随模块在 GPU/CPU 间移动 (No gradient calculation during learning, automatic GPU/CPU transfer)
            "pixel_std", torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1), False
        )
        if self.config.NO_SAM:
            ### im1k + mae pre-trained vitb
            self.image_encoder = vitdet.VITBEncoder(
                image_size=image_size, output_feature_dim=prompt_embed_dim
            )
            self.matched_param_names = self.image_encoder.matched_param_names
        else:
            ### SAM vitb
            self.image_encoder = ImageEncoderViT(
                depth=encoder_depth,
                embed_dim=encoder_embed_dim,
                img_size=image_size,
                mlp_ratio=4,
                norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                num_heads=encoder_num_heads,
                patch_size=vit_patch_size,
                qkv_bias=True,
                use_rel_pos=True,
                global_attn_indexes=encoder_global_attn_indexes,
                window_size=14,
                out_chans=prompt_embed_dim,
            )
        if self.config.USE_SAM_DECODER:
            # SAM DECODER
            # Not used, just produce null embeddings
            self.prompt_encoder = PromptEncoder(
                embed_dim=prompt_embed_dim,
                image_embedding_size=(image_embedding_size, image_embedding_size),
                input_image_size=(image_size, image_size),
                mask_in_chans=16,
            )
            for param in self.prompt_encoder.parameters():
                param.requires_grad = False
            self.mask_decoder = MaskDecoder(
                num_multimask_outputs=3,  # keypoint, road
                transformer=TwoWayTransformer(
                    depth=2,
                    embedding_dim=prompt_embed_dim,
                    mlp_dim=2048,
                    num_heads=8,
                ),
                transformer_dim=prompt_embed_dim,
                iou_head_depth=3,
                iou_head_hidden_dim=256,
            )
        else:
            #### Naive decoder
            activation = nn.GELU
            self.map_decoder = nn.Sequential(
                nn.ConvTranspose2d(encoder_output_dim, 128, kernel_size=2, stride=2),
                LayerNorm2d(128),
                activation(),
                nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(32, 2, kernel_size=2, stride=2),
            )

            # NOTE 使用多个 Mask Decoder 并进行 ensemble 的方式 (Multiple Mask Decoders are used and ensemble.)
            # 最终目标是 (Ultimately,)
            # NOTE 1. 增加 Decoder 数量 (Increase the number of decoders)
            # NOTE 2. 添加增大 Decoder 间距离的 loss (Add a loss that increases the distance between decoders.)

        #### TOPONet
        self.bilinear_sampler = BilinearSampler(config)
        self.topo_net = TopoNet(config, 256)

        #### LORA
        if config.ENCODER_LORA:
            r = self.config.LORA_RANK
            lora_layer_selection = None
            assert r > 0
            if lora_layer_selection:
                self.lora_layer_selection = lora_layer_selection
            else:
                self.lora_layer_selection = list(
                    range(len(self.image_encoder.blocks))
                )  # Only apply lora to the image encoder by default
            # create for storage, then we can init them or load weights
            self.w_As = []  # These are linear layers
            self.w_Bs = []
            # lets freeze first
            for param in self.image_encoder.parameters():
                param.requires_grad = False
            # Here, we do the surgery
            for t_layer_i, blk in enumerate(self.image_encoder.blocks):
                # If we only want few lora layer instead of all
                if t_layer_i not in self.lora_layer_selection:
                    continue
                w_qkv_linear = blk.attn.qkv
                dim = w_qkv_linear.in_features
                w_a_linear_q = nn.Linear(dim, r, bias=False)
                w_b_linear_q = nn.Linear(r, dim, bias=False)
                w_a_linear_v = nn.Linear(dim, r, bias=False)
                w_b_linear_v = nn.Linear(r, dim, bias=False)
                self.w_As.append(w_a_linear_q)
                self.w_Bs.append(w_b_linear_q)
                self.w_As.append(w_a_linear_v)
                self.w_Bs.append(w_b_linear_v)
                blk.attn.qkv = _LoRA_qkv(
                    w_qkv_linear,
                    w_a_linear_q,
                    w_b_linear_q,
                    w_a_linear_v,
                    w_b_linear_v,
                )
            # Init LoRA params
            for w_A in self.w_As:
                nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
            for w_B in self.w_Bs:
                nn.init.zeros_(w_B.weight)

        #### Losses
        if self.config.FOCAL_LOSS:
            self.mask_criterion = partial(
                torchvision.ops.sigmoid_focal_loss, reduction="mean"
            )
        else:
            self.mask_criterion = torch.nn.BCEWithLogitsLoss()

        self.topo_criterion = torch.nn.BCEWithLogitsLoss(reduction="none")

        #### Metrics
        self.train_keypoint_iou = BinaryJaccardIndex(threshold=0.5)
        self.train_road_iou = BinaryJaccardIndex(threshold=0.5)
        self.train_topo_f1 = F1Score(task="binary", threshold=0.5, ignore_index=-1)

        self.val_keypoint_iou = BinaryJaccardIndex(threshold=0.5)
        self.val_road_iou = BinaryJaccardIndex(threshold=0.5)
        self.val_topo_f1 = F1Score(task='binary', threshold=0.5, ignore_index=-1)

        # testing only, not used in training
        self.keypoint_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)
        self.road_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)
        self.topo_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)
        if self.config.NO_SAM:
            return

        with open(config.SAM_CKPT_PATH, "rb") as f:
            ckpt_state_dict = torch.load(f)

            ## Resize pos embeddings, if needed
            if image_size != 1024:
                new_state_dict = self.resize_sam_pos_embed(
                    ckpt_state_dict,
                    image_size,
                    vit_patch_size,
                    encoder_global_attn_indexes,
                )
                ckpt_state_dict = new_state_dict

            matched_names = []
            mismatch_names = []
            state_dict_to_load = {}
            for k, v in self.named_parameters():
                if k in ckpt_state_dict and v.shape == ckpt_state_dict[k].shape:
                    matched_names.append(k)
                    state_dict_to_load[k] = ckpt_state_dict[k]
                else:
                    mismatch_names.append(k)
            # print("###### Matched params ######")
            # pprint.pprint(matched_names)
            # print("###### Mismatched params ######")
            # pprint.pprint(mismatch_names)

            self.matched_param_names = set(matched_names)
            self.load_state_dict(state_dict_to_load, strict=False)

    def resize_sam_pos_embed(
        self, state_dict, image_size, vit_patch_size, encoder_global_attn_indexes
    ):
        """
        根据当前输入分辨率调整 SAM checkpoint 中的位置编码。

        SAM 预训练权重默认面向 1024 输入；当 PATCH_SIZE 改变时，需要插值调整
        image_encoder.pos_embed，以及全局注意力层使用的相对位置编码。

        返回:
            new_state_dict: 已适配当前 image_size 的权重字典。
        """
        new_state_dict = {k: v for k, v in state_dict.items()}
        pos_embed = new_state_dict["image_encoder.pos_embed"]
        token_size = int(image_size // vit_patch_size)
        if pos_embed.shape[1] != token_size:
            # Copied from SAMed
            # resize pos embedding, which may sacrifice the performance, but I have no better idea
            pos_embed = pos_embed.permute(0, 3, 1, 2)  # [b, c, h, w]
            pos_embed = F.interpolate(
                pos_embed,
                (token_size, token_size),
                mode="bilinear",
                align_corners=False,
            )
            pos_embed = pos_embed.permute(0, 2, 3, 1)  # [b, h, w, c]
            new_state_dict["image_encoder.pos_embed"] = pos_embed
            rel_pos_keys = [k for k in state_dict.keys() if "rel_pos" in k]
            global_rel_pos_keys = [
                k
                for k in rel_pos_keys
                if any([str(i) in k for i in encoder_global_attn_indexes])
            ]
            for k in global_rel_pos_keys:
                rel_pos_params = new_state_dict[k]
                h, w = rel_pos_params.shape
                rel_pos_params = rel_pos_params.unsqueeze(0).unsqueeze(0)
                rel_pos_params = F.interpolate(
                    rel_pos_params,  # [1, 1, h, w]
                    (token_size * 2 - 1, w),
                    mode="bilinear",
                    align_corners=False,
                )
                new_state_dict[k] = rel_pos_params[0, 0, ...]
        return new_state_dict

    def forward(self, rgb, graph_points, pairs, valid):
        """
        执行一次完整前向传播：图像分割 + 局部拓扑预测。

        参数:
            rgb: [B, H, W, C]，输入图像。
            graph_points: [B, N_points, 2]，图节点坐标。
            pairs: [B, N_samples, N_pairs, 2]，候选连接边的点索引。
            valid: [B, N_samples, N_pairs]，候选边有效性标记。

        返回:
            mask_logits: [B, H, W, 2]，关键点/道路的原始分割 logits。
            mask_scores: [B, H, W, 2]，sigmoid 后的分割概率。
            topo_logits: [B, N_samples, N_pairs, 1]，候选边连接 logits。
            topo_scores: [B, N_samples, N_pairs, 1]，候选边连接概率。
        """
        # rgb: [B, H, W, C]
        # graph_points: [B, N_points, 2]
        # pairs: [B, N_samples, N_pairs, 2]
        # valid: [B, N_samples, N_pairs]

        # Check for valid entries here if necessary for debugging the forward pass
        # if torch.sum(valid) == 0:
        #     # This batch has zero valid topo entries
        #     #print("Forward pass received a batch with zero valid topo samples.")
        #     pass # Keep forward clean; typically you just continue execution
        # else:
        #     print("valid topo entries found")

        x = rgb.permute(0, 3, 1, 2)  # [B, C, H, W]
        x = (x - self.pixel_mean) / self.pixel_std

        # [B, |256, image_size / vit_patch_size, image_size / vit_patch_size]
        image_embeddings = self.image_encoder(x)

        # mask_logits, mask_scores: [B, 2, H, W]
        if self.config.USE_SAM_DECODER:
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None, boxes=None, masks=None
            )
            low_res_logits, iou_predictions = self.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
            )
            mask_logits = F.interpolate(
                low_res_logits,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )
            mask_scores = torch.sigmoid(mask_logits)
        else:
            mask_logits = self.map_decoder(image_embeddings)  # Navie Decoder
            mask_scores = torch.sigmoid(mask_logits)  # 0 -> keypoint, 1 -> road

        ## Predicts local topology
        # 通过 image embedding + mask 采样 graph points 周围的 feature (Sampling features around graph points through image embedding + mask)
        # target_feature, target_point, source_feature
        point_features, newpoint, point_features_o = self.bilinear_sampler(
            image_embeddings, graph_points, mask_scores
        )  # [B, N_points, D], [B, N_points, 2], [B, N_points, D]

        # [B, N_sample, N_pair, 1]
        topo_logits, topo_scores = self.topo_net(
            newpoint,
            point_features,
            graph_points,
            point_features_o,
            pairs,
            valid,
            mask_scores,
        )
        # [B, 2, H, W] => [B, H, W, 3]
        mask_logits = mask_logits.permute(0, 2, 3, 1)  # [B, H, W, 2]
        mask_scores = mask_scores.permute(0, 2, 3, 1)  # [B, H, W, 2]
        return mask_logits, mask_scores, topo_logits, topo_scores

    def training_step(self, batch, batch_idx):
        """
        Lightning 训练单步。

        流程:
            1. 从 batch 中取图像、mask 标签和拓扑候选边。
            2. 前向得到分割结果与拓扑结果。
            3. 计算 mask BCE/focal loss 与拓扑 BCE loss。
            4. 只在 valid=1 的候选边上累计拓扑损失。
            5. 记录训练日志并更新 IoU/F1 指标。

        返回:
            loss: mask_loss + topo_loss，用于反向传播。
        """
        # num_valid_topo_batch_sum = batch.get("num_valid_topo", torch.tensor(0)).sum().item()

        # masks: [B, H, W]
        rgb, keypoint_mask, road_mask = (
            batch["rgb"],
            batch["keypoint_mask"],
            batch["road_mask"],
        )
        graph_points, pairs, valid = (
            batch["graph_points"],
            batch["pairs"],
            batch["valid"],
        )
        # [B, H, W, 3]
        mask_logits, mask_scores, topo_logits, topo_scores = self(
            rgb, graph_points, pairs, valid
        )
        # if torch.any(torch.isnan(topo_scores)):
        #     print(f"CRITICAL: NaN detected in model's topo scores! Check forward pass logic.")
        # Print the dimensions of each variable:
        # print(f"rgb shape: {rgb.shape}")
        # print(f"graph_points shape: {graph_points.shape}")
        # print(f"pairs shape: {pairs.shape}")
        # print(f"valid shape: {valid.shape}")

        # print(f"mask_logits shape: {mask_logits.shape}")
        # print(f"mask_scores shape: {mask_scores.shape}")
        # print(f"topo_logits shape: {topo_logits.shape}")
        # print(f"topo_scores shape: {topo_scores.shape}")

        gt_masks = torch.stack([keypoint_mask, road_mask], dim=3)
        # mask_loss = self.mask_criterion(mask_logits, gt_masks)
        bce_loss = self.mask_criterion(mask_logits, gt_masks)
        mask_loss = bce_loss

        topo_gt, topo_loss_mask = batch["connected"].to(torch.int32), valid.to(
            torch.float32
        )
        # [B, N_samples, N_pairs, 1]
        topo_loss = self.topo_criterion(
            topo_logits, topo_gt.unsqueeze(-1).to(torch.float32)
        )

        topo_loss *= topo_loss_mask.unsqueeze(-1)
        # topo_loss = torch.nansum(torch.nansum(topo_loss) / topo_loss_mask.sum())
        topo_loss = topo_loss.sum() / topo_loss_mask.sum()

        # topo_loss_per_element = self.topo_criterion( # Renamed for clarity
        #     topo_logits, topo_gt.unsqueeze(-1).to(torch.float32)
        # )

        # FIX 1: Apply mask and manually aggregate cleanly
        # Use torch.sum() to aggregate the masked loss elements only where the mask is > 0
        # masked_topo_loss = topo_loss_per_element * topo_loss_mask.unsqueeze(-1)

        # # Calculate the mean loss over only the valid (non-zero mask) entries
        # # Use .clamp(min=1) to prevent division by zero if mask sum is 0
        # valid_entries = topo_loss_mask.sum()
        # topo_loss = masked_topo_loss.sum() / valid_entries.clamp(min=1).to(torch.float32)

        loss = mask_loss + topo_loss

        # --- Use the retrieved value for debugging/logging ---
        # if batch_idx % 10 == 0:
        #     print(f"(training) Batch {batch_idx}: Total valid topo samples in this batch: {num_valid_topo_batch_sum}")
        #     if num_valid_topo_batch_sum == 0 and valid_entries.item() == 0:
        #          print("WARNING: This batch has zero valid data points for topo loss calculation.")

        # if batch_idx % 10 == 0 and batch_idx > 0: # Check every 10 batches
        #     for name, param in self.named_parameters():
        #         if param.grad is not None and param.grad.abs().sum() > 0:
        #             # Found at least one parameter that has a gradient and is being updated.
        #             #print(f"Gradients found for {name}")
        #             break
        #     else:
        #         print("CRITICAL ERROR: No gradients found for any parameter in this batch.", batch_idx)

        if torch.any(torch.isnan(loss)):
            print("NaN detected in loss. Using default loss value.")
            loss = torch.tensor(0.0, device=loss.device)

        # self.log(
        #     "train_mask_loss", mask_loss, on_step=True, on_epoch=False, prog_bar=True
        # )
        # self.log(
        #     "train_topo_loss", topo_loss, on_step=True, on_epoch=False, prog_bar=True
        # )
        # self.log("train_loss", loss, on_step=True, on_epoch=False, prog_bar=True)

        self.log('train_bce_loss', bce_loss, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_mask_loss', mask_loss, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_topo_loss', topo_loss, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_loss', loss, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)

        # Track metrics during training similar to validation
        self.train_keypoint_iou.update(mask_scores[..., 0], keypoint_mask)
        self.train_road_iou.update(mask_scores[..., 1], road_mask)

        valid = valid.to(torch.int32)
        topo_gt = (1 - valid) * -1 + valid * topo_gt
        self.train_topo_f1.update(topo_scores, topo_gt.unsqueeze(-1))

        return loss

    def on_train_epoch_end(self): # not on_training_epoch_end
        """
        每个训练 epoch 结束时汇总并记录训练集指标，然后重置指标缓存。
        """
        keypoint_iou = self.train_keypoint_iou.compute()
        road_iou = self.train_road_iou.compute()
        topo_f1 = self.train_topo_f1.compute()
        self.log("train_keypoint_iou", keypoint_iou, sync_dist=True)
        self.log("train_road_iou", road_iou, sync_dist=True)
        self.log("train_topo_f1", topo_f1, sync_dist=True)
        self.train_keypoint_iou.reset()
        self.train_road_iou.reset()
        self.train_topo_f1.reset()

    def validation_step(self, batch, batch_idx):
        """
        Lightning 验证单步。

        与 training_step 类似，但只记录验证损失和指标；在第一个 batch 额外把
        输入图像、GT mask 和预测 mask 写入 logger，便于观察分割质量。
        """
        #num_valid_topo_batch_sum = batch.get("num_valid_topo", torch.tensor(0)).sum()

        # masks: [B, H, W]
        rgb, keypoint_mask, road_mask = (
            batch["rgb"],
            batch["keypoint_mask"],
            batch["road_mask"],
        )
        graph_points, pairs, valid = (
            batch["graph_points"],
            batch["pairs"],
            batch["valid"],
        )
        # masks: [B, H, W, 2] topo: [B, N_samples, N_pairs, 1]
        mask_logits, mask_scores, topo_logits, topo_scores = self(
            rgb, graph_points, pairs, valid
        )
        gt_masks = torch.stack([keypoint_mask, road_mask], dim=3)

        # mask_loss = self.mask_criterion(mask_logits, gt_masks)
        bce_loss = self.mask_criterion(mask_logits, gt_masks)
        mask_loss = bce_loss

        topo_gt, topo_loss_mask = batch["connected"].to(torch.int32), valid.to(
            torch.float32
        )
        # [B, N_samples, N_pairs, 1]
        topo_loss = self.topo_criterion(
            topo_logits, topo_gt.unsqueeze(-1).to(torch.float32)
        )
        topo_loss *= topo_loss_mask.unsqueeze(-1)
        topo_loss = topo_loss.sum() / topo_loss_mask.sum()

        # topo_loss_per_element = self.topo_criterion( # Renamed for clarity
        #     topo_logits, topo_gt.unsqueeze(-1).to(torch.float32)
        # )

        # # FIX 1: Apply mask and manually aggregate cleanly
        # # Use torch.sum() to aggregate the masked loss elements only where the mask is > 0
        # masked_topo_loss = topo_loss_per_element * topo_loss_mask.unsqueeze(-1)

        # # Calculate the mean loss over only the valid (non-zero mask) entries
        # # Use .clamp(min=1) to prevent division by zero if mask sum is 0
        # valid_entries = topo_loss_mask.sum()
        # topo_loss = masked_topo_loss.sum() / valid_entries.clamp(min=1).to(torch.float32)

        # print(f"(validation) Batch {batch_idx}: Total valid topo samples in this batch: {num_valid_topo_batch_sum}")
        # if num_valid_topo_batch_sum == 0 and valid_entries.item() == 0:
        #     print("WARNING: This batch has zero valid data points for topo loss calculation.")
        loss = mask_loss + topo_loss
        # self.log(
        #     "val_mask_loss", mask_loss, on_step=False, on_epoch=True, prog_bar=True
        # )
        # self.log(
        #     "val_topo_loss", topo_loss, on_step=False, on_epoch=True, prog_bar=True
        # )
        # self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        self.log('val_bce_loss', bce_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_mask_loss', mask_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True) # about 0.6
        self.log('val_topo_loss', topo_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True) # about 0.8
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        # Log images
        if batch_idx == 0:
            max_viz_num = 20 # 4
            viz_rgb = rgb[:max_viz_num, :, :]
            viz_pred_keypoint = mask_scores[:max_viz_num, :, :, 0]
            viz_pred_road = mask_scores[:max_viz_num, :, :, 1]
            viz_gt_keypoint = keypoint_mask[:max_viz_num, ...]
            viz_gt_road = road_mask[:max_viz_num, ...]

            # Add these lines:
            print(f"Pred Keypoint Min: {viz_pred_keypoint.min().item()}, Max: {viz_pred_keypoint.max().item()}, Mean: {viz_pred_keypoint.mean().item()}")
            print(f"Pred Road Min: {viz_pred_road.min().item()}, Max: {viz_pred_road.max().item()}, Mean: {viz_pred_road.mean().item()}")

            columns = ["rgb", "gt_keypoint", "gt_road", "pred_keypoint", "pred_road"]
            data = [
                [wandb.Image(x.cpu().numpy()) for x in row]
                for row in list(
                    zip(
                        viz_rgb,
                        viz_gt_keypoint,
                        viz_gt_road,
                        # rows swopped
                        viz_pred_keypoint,
                        viz_pred_road
                    )
                )
            ]
            self.logger.log_table(key="viz_table", columns=columns, data=data)

        # road_mask = (road_mask > 0.5).float()
        self.val_keypoint_iou.update(mask_scores[..., 0], keypoint_mask)
        self.val_road_iou.update(mask_scores[..., 1], road_mask)

        valid = valid.to(torch.int32)
        topo_gt = (1 - valid) * -1 + valid * topo_gt
        self.val_topo_f1.update(topo_scores, topo_gt.unsqueeze(-1))

    def on_validation_epoch_end(self):
        """
        每个验证 epoch 结束时汇总并记录验证集 IoU/F1 指标，然后重置指标缓存。
        """
        keypoint_iou = self.val_keypoint_iou.compute()
        road_iou = self.val_road_iou.compute()
        topo_f1 = self.val_topo_f1.compute()
        self.log("val_keypoint_iou", keypoint_iou, sync_dist=True)
        self.log("val_road_iou", road_iou, sync_dist=True)
        self.log("val_topo_f1", topo_f1, sync_dist=True)
        self.val_keypoint_iou.reset()
        self.val_road_iou.reset()
        self.val_topo_f1.reset()

    def test_step(self, batch, batch_idx):
        """
        Lightning 测试单步。

        功能:
            1. 前向推理得到 mask 和拓扑概率。
            2. 更新关键点、道路、拓扑的 PR 曲线统计。
            3. 将 mask 预测和 GT 保存为 .npy，供离线阈值计算脚本使用。
        """
        # masks: [B, H, W]
        rgb, keypoint_mask, road_mask = (
            batch["rgb"],
            batch["keypoint_mask"],
            batch["road_mask"],
        )
        graph_points, pairs, valid = (
            batch["graph_points"],
            batch["pairs"],
            batch["valid"],
        )
        # masks: [B, H, W, 2] topo: [B, N_samples, N_pairs, 1]
        mask_logits, mask_scores, topo_logits, topo_scores = self(
            rgb, graph_points, pairs, valid
        )
        topo_gt, topo_loss_mask = batch["connected"].to(torch.int32), valid.to(
            torch.float32
        )
        self.keypoint_pr_curve.update(
            mask_scores[..., 0], keypoint_mask.to(torch.int32)
        )
        self.road_pr_curve.update(mask_scores[..., 1], road_mask.to(torch.int32))

        # Save predictions and GT to disk for offline threshold computation
        try:
            save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'compute_threshold', 'dump', f'batch_{batch_idx:06d}')
            os.makedirs(save_dir, exist_ok=True)
            # predictions to uint8 [0,255]
            kp_pred_u8 = torch.round(mask_scores[..., 0].detach().clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            road_pred_u8 = torch.round(mask_scores[..., 1].detach().clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            # ground truth to uint8 {0,1}
            kp_gt_u8 = (keypoint_mask > 0.5).to(torch.uint8).cpu().numpy()
            road_gt_u8 = (road_mask > 0.5).to(torch.uint8).cpu().numpy()
            # save arrays
            np.save(os.path.join(save_dir, 'pred_kp_mask.npy'), kp_pred_u8)
            np.save(os.path.join(save_dir, 'gt_kp_mask.npy'), kp_gt_u8)
            np.save(os.path.join(save_dir, 'pred_road_mask.npy'), road_pred_u8)
            np.save(os.path.join(save_dir, 'gt_road_mask.npy'), road_gt_u8)
            del kp_pred_u8, road_pred_u8, kp_gt_u8, road_gt_u8
        except Exception as e:
            print(f'[test_step] Error saving masks for batch {batch_idx}: {e}')

        valid = valid.to(torch.int32)
        topo_gt = (1 - valid) * -1 + valid * topo_gt
        self.topo_pr_curve.update(topo_scores, topo_gt.unsqueeze(-1).to(torch.int32))

        # Apply the ignore index logic
        # Where 'valid' is 0, replace the ground truth with -1 (the ignore index)
        # torch.where is cleaner than the math you used previously
        # topo_gt_with_ignore = torch.where(valid == 0,
        #                                   torch.tensor(-1, device=self.device, dtype=torch.int32),
        #                                   topo_gt)

        # num_valid_samples = (valid == 1).sum().item()
        # total_samples = valid.numel()
        # print(f"Batch {batch_idx}: Valid Topo Samples = {num_valid_samples}/{total_samples}")

        # # Update the metric using the scores (float probabilities) and the target with ignore_index
        # # The metric handles the ignore_index internally now
        # self.topo_pr_curve.update(
        #     preds=topo_scores.flatten(), # Flatten might be needed depending on the metric's input expectations for binary PR curve
        #     target=topo_gt_with_ignore.unsqueeze(-1).flatten()
        # )

    def on_test_end(self):
        """
        测试结束后基于累计的 PR 曲线寻找各任务的最佳 F1 阈值。
        """
        def find_best_threshold(pr_curve_metric, category):
            """
            从一个 BinaryPrecisionRecallCurve 指标中计算最佳 F1 阈值，并打印/记录结果。
            """
            print(f"======= {category} ======")
            try:
                precision, recall, thresholds = pr_curve_metric.compute()

                # Align lengths if needed (torchmetrics often returns len(thresholds) == len(pr) - 1)
                if thresholds is not None and thresholds.numel() == precision.numel() - 1:
                    precision = precision[:-1]
                    recall = recall[:-1]

                # Compute F1 robustly: handle 0/0 and NaNs
                denom = precision + recall
                valid = torch.isfinite(precision) & torch.isfinite(recall) & (denom > 0)
                if valid.sum() == 0:
                    print(f'No valid precision/recall points for {category}. Skipping.')
                    return

                # f1_scores = 2 * (precision * recall) / (precision + recall)

                f1_scores = torch.zeros_like(precision)
                f1_scores[valid] = 2 * (precision[valid] * recall[valid]) / (denom[valid] + 1e-6)

                best_threshold_index = torch.argmax(f1_scores)
                best_threshold = thresholds[best_threshold_index] if thresholds is not None else torch.tensor(float('nan'))
                best_precision = precision[best_threshold_index]
                best_recall = recall[best_threshold_index]
                best_f1 = f1_scores[best_threshold_index]
                #print(
                #    f"Best threshold {best_threshold}, P={best_precision} R={best_recall} F1={best_f1}"
                #)
                print(f'Best threshold {best_threshold:.6f}, P={best_precision:.6f} R={best_recall:.6f} F1={best_f1:.6f}')
                if self.global_rank == 0 and hasattr(self.logger, 'experiment'):
                    # Log as text for visibility
                    self.logger.experiment.add_text(
                        f'{category}_best_threshold',
                        f'Best threshold {float(best_threshold):.6f}, P={float(best_precision):.6f} R={float(best_recall):.6f} F1={float(best_f1):.6f}'
                    )
            except Exception as e:
                print(f'Error while computing best threshold for {category}: {e}')
            finally:
                # Ensure metric state is cleared regardless of outcome
                pr_curve_metric.reset()

        print("======= Finding best thresholds ======")
        find_best_threshold(self.keypoint_pr_curve, "keypoint")
        find_best_threshold(self.road_pr_curve, "road")
        find_best_threshold(self.topo_pr_curve, "topo")

    def configure_optimizers(self):
        """
        配置正式训练使用的优化器和学习率调度器。

        参数组策略:
            - 可选训练 SAM image encoder，通常使用更小学习率。
            - LoRA 模式下只训练 qkv 中新增的低秩参数。
            - decoder 与 topo_net 使用基础学习率。

        返回:
            Lightning 可识别的 optimizer + lr_scheduler 配置字典。
        """
        param_dicts = []
        if not self.config.FREEZE_ENCODER and not self.config.ENCODER_LORA:
            encoder_params = {
                "params": [
                    p
                    for k, p in self.image_encoder.named_parameters()
                    if "image_encoder." + k in self.matched_param_names
                ],
                "lr": self.config.BASE_LR * self.config.ENCODER_LR_FACTOR,
            }
            param_dicts.append(encoder_params)
        if self.config.ENCODER_LORA:
            # LoRA params only
            encoder_params = {
                "params": [
                    p
                    for k, p in self.image_encoder.named_parameters()
                    if "qkv.linear_" in k
                ],
                "lr": self.config.BASE_LR,
            }
            param_dicts.append(encoder_params)

        if self.config.USE_SAM_DECODER:
            matched_decoder_params = {
                "params": [
                    p
                    for k, p in self.mask_decoder.named_parameters()
                    if "mask_decoder." + k in self.matched_param_names
                ],
                "lr": self.config.BASE_LR * 0.1,
            }
            fresh_decoder_params = {
                "params": [
                    p
                    for k, p in self.mask_decoder.named_parameters()
                    if "mask_decoder." + k not in self.matched_param_names
                ],
                "lr": self.config.BASE_LR,
            }
            decoder_params = [matched_decoder_params, fresh_decoder_params]
        else:
            decoder_params = [
                {
                    "params": [p for p in self.map_decoder.parameters()],
                    "lr": self.config.BASE_LR,
                }
            ]
        param_dicts += decoder_params

        topo_net_params = [
            {
                "params": [p for p in self.topo_net.parameters()],
                "lr": self.config.BASE_LR,
            }
        ]
        param_dicts += topo_net_params

        for i, param_dict in enumerate(param_dicts):
            param_num = sum([int(p.numel()) for p in param_dict["params"]])
            print(f"optim param dict {i} params num: {param_num}")

        optimizer = torch.optim.AdamW(
            param_dicts, lr=self.config.BASE_LR, betas=(0.9, 0.999), weight_decay=0.1
        )
        step_lr = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                9,
            ],
            gamma=0.1,
        )
        return {
            "lr_scheduler": step_lr,
            "optimizer": optimizer,

            #"gradient_clip_val": 1.0,  # Add this line
            #"gradient_clip_algorithm": "norm",
        }

    def configure_optimizers_debug(self):
        """
        调试用优化器配置：用单一学习率训练模块内所有参数。

        该方法不会被 Lightning 自动使用，除非手动把 configure_optimizers 指向它。
        """
        # TEMPORARY TEST: Update ALL parameters with a single LR
        optimizer = torch.optim.AdamW(
            self.parameters(), # Pass all parameters of the LightningModule
            lr=1e-4,
            #betas=(0.9, 0.999),
            #weight_decay=0.1
        )
        return optimizer # Return just the optimizer for simplicity
