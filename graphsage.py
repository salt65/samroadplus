import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGE1Layer(nn.Module):
    def __init__(self, hidden_dim):
        super(GraphSAGE1Layer, self).__init__()
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neigh_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, node_features, pairs, pairs_valid):
        """
        node_features: [B, N_points, C]
        pairs: [B, N_samples, N_pairs, 2]
        pairs_valid: [B, N_samples, N_pairs]

        return:
            message: [B, N_points, C]
        """
        B, N_points, C = node_features.shape
        device = node_features.device
        dtype = node_features.dtype

        pairs_flat = pairs.reshape(B, -1, 2).long().to(device)
        valid_flat = pairs_valid.reshape(B, -1).bool().to(device)

        neigh_sum = torch.zeros_like(node_features)
        neigh_count = torch.zeros(B, N_points, 1, device=device, dtype=dtype)

        for b in range(B):
            valid_edges = valid_flat[b]
            if valid_edges.sum() == 0:
                continue

            src_idx = pairs_flat[b, valid_edges, 0]
            tgt_idx = pairs_flat[b, valid_edges, 1]

            src_feat = node_features[b, src_idx]
            tgt_feat = node_features[b, tgt_idx]

            # undirected message passing
            neigh_sum[b].index_add_(0, src_idx, tgt_feat)
            neigh_sum[b].index_add_(0, tgt_idx, src_feat)

            one = torch.ones(src_idx.shape[0], 1, device=device, dtype=dtype)
            neigh_count[b].index_add_(0, src_idx, one)
            neigh_count[b].index_add_(0, tgt_idx, one)

        neigh_mean = neigh_sum / neigh_count.clamp(min=1.0)

        message = self.self_proj(node_features) + self.neigh_proj(neigh_mean)
        message = F.relu(message)
        message = self.out_proj(message)

        return message