# dd2/models/pointmeanflow.py
import torch
import torch.nn as nn
import math
from torch.cuda.amp import GradScaler, autocast
import numpy as np # Trainer needs this

# --- 辅助模块 (无需改动) ---
def farthest_point_sample(xyz, npoint):
    device = xyz.device; B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)
        dist_sq = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist_sq < distance; distance[mask] = dist_sq[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def index_points(points, idx):
    device = points.device; B = points.shape[0]
    view_shape = list(idx.shape); view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape); repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]

def manual_cdist(x1, x2):
    x1_sq = x1.pow(2).sum(dim=-1, keepdim=True)
    x2_sq = x2.pow(2).sum(dim=-1, keepdim=True).transpose(-2, -1)
    dist_sq = x1_sq + x2_sq - 2 * torch.bmm(x1, x2.transpose(-2, -1))
    return torch.clamp(dist_sq, min=0.0)

class LocalTransformerEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, nhead=4):
        super().__init__(); self.embedding = nn.Linear(in_channels, out_channels)
        encoder_layer = nn.TransformerEncoderLayer(d_model=out_channels, nhead=nhead, dim_feedforward=out_channels*2, batch_first=True, dropout=0.0)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
    def forward(self, grouped_features):
        B, S, K, C = grouped_features.shape; grouped_features = grouped_features.view(B * S, K, C)
        transformed = self.transformer(self.embedding(grouped_features))
        return torch.max(transformed, dim=1)[0].view(B, S, -1)

class HierarchicalFeatureLayer(nn.Module):
    def __init__(self, npoint, k, in_channels, out_channels, spatial_dim):
        super().__init__(); self.npoint, self.k = npoint, k
        self.local_encoder = LocalTransformerEncoder(in_channels + spatial_dim, out_channels)
    def forward(self, xyz, features):
        fps_idx = farthest_point_sample(xyz, self.npoint); new_xyz = index_points(xyz, fps_idx)
        dist_sq = manual_cdist(new_xyz, xyz); knn_idx = dist_sq.topk(self.k, dim=-1, largest=False).indices
        grouped_xyz_norm = index_points(xyz, knn_idx) - new_xyz.unsqueeze(2)
        grouped_features = index_points(features, knn_idx)
        local_input = torch.cat([grouped_xyz_norm, grouped_features], dim=-1)
        new_features = self.local_encoder(local_input)
        return new_xyz, new_features

# --- ✅ 修正后的 PointSwinEncoder ---
class PointSwinEncoder(nn.Module):
    def __init__(self, state_dim, model_dim, spatial_dim):
        super().__init__()
        self.spatial_dim = spatial_dim; feature_dim = state_dim - spatial_dim
        self.block1 = HierarchicalFeatureLayer(128, 32, feature_dim, 128, spatial_dim)
        self.block2 = HierarchicalFeatureLayer(32, 32, 128, 256, spatial_dim)
        # 编码器现在专注于局部关系
        self.final_transformer = LocalTransformerEncoder(256 + spatial_dim, model_dim) 
        
    def forward(self, state_vector):
        xyz = state_vector[..., :self.spatial_dim]; features = state_vector[..., self.spatial_dim:]
        xyz1, features1 = self.block1(xyz, features); xyz2, features2 = self.block2(xyz1, features1)
        B, N_f, C = xyz2.shape
        
        # 只使用局部相对坐标和局部特征作为输入
        final_input_xyz_norm = xyz2.unsqueeze(2).expand(-1, -1, N_f, -1) - xyz2.unsqueeze(1)
        final_input_features = features2.unsqueeze(2).expand(-1, -1, N_f, -1)
        
        final_input = torch.cat([final_input_xyz_norm, final_input_features], dim=-1)
        
        return self.final_transformer(final_input)

def modulate(x, scale, shift): return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, dim, nfreq=256):
        super().__init__(); self.mlp = nn.Sequential(nn.Linear(nfreq, dim), nn.SiLU(), nn.Linear(dim, dim)); self.nfreq = nfreq
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2; freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]; return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    def forward(self, t): return self.mlp(self.timestep_embedding(t, self.nfreq))

# --- ✅ 修正后的 PointSwinMeanFlow 模型 ---
class PointSwinMeanFlow(nn.Module):
    def __init__(self, state_dim, model_dim, num_output_points, spatial_dim, num_layers=6, num_heads=4):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.state_dim = state_dim
        self.encoder = PointSwinEncoder(state_dim, model_dim, spatial_dim)
        
        self.queries = nn.Parameter(torch.randn(num_output_points, model_dim))
        self.t_embedder = TimestepEmbedder(model_dim)
        self.r_embedder = TimestepEmbedder(model_dim) # ✅ 重新加入r_embedder
        
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_dim, 2 * model_dim))
        decoder_layer = nn.TransformerDecoderLayer(d_model=model_dim, nhead=num_heads, dim_feedforward=model_dim*4, batch_first=True, dropout=0.0)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(model_dim, state_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.constant_(self.output_proj.weight, 0)
        nn.init.constant_(self.output_proj.bias, 0)
        
    def get_residual_flow_params(self):
        return self.parameters()

    def get_rigid_transform_params(self):
        return [] # 不再有刚性变换参数
        
    def forward(self, z, t, r):
        B, N, D = z.shape
        device = z.device
        
        z_float32 = z.float()
        
        # 编码器现在只接收插值点云z
        memory = self.encoder(z_float32) 
        
        # 解码器的上下文来自时间t和r
        c = self.t_embedder(t.squeeze(-1)) + self.r_embedder(r.squeeze(-1))
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        
        queries_mod = modulate(self.queries.unsqueeze(0).repeat(B, 1, 1).float(), scale, shift)
        
        decoded_features = self.decoder(tgt=queries_mod, memory=memory)
        # 输出直接是总流场
        total_flow = self.output_proj(decoded_features)
        
        return total_flow