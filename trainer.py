# trainer.py
import torch
import numpy as np
from torch.nn.attention import SDPBackend, sdpa_kernel # <-- 在文件顶部与其他import语句一起添加此行

class MeanFlowTrainer:
    """封装了MeanFlow训练的核心逻辑"""
    def __init__(self, flow_ratio=0.5, time_dist=('lognorm', -0.4, 1.0), lambda_feature=1.0, spatial_dim=2, bidirectional=False):
        self.flow_ratio, self.time_dist, self.lambda_feature = flow_ratio, time_dist, lambda_feature
        self.spatial_dim = spatial_dim
        self.bidirectional = bidirectional # 新增: 存储双向损失标志

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[1], self.time_dist[2]
            samples = 1/(1+np.exp(-(np.random.randn(batch_size, 2)*sigma+mu)))
        else: samples = np.random.rand(batch_size, 2)
        t_np, r_np = np.maximum(samples[:, 0], samples[:, 1]), np.minimum(samples[:, 0], samples[:, 1])
        indices = np.random.permutation(batch_size)[:int((1.0 - self.flow_ratio) * batch_size)]
        r_np[indices] = t_np[indices]
        return torch.tensor(t_np, dtype=torch.float32, device=device).unsqueeze(1), \
               torch.tensor(r_np, dtype=torch.float32, device=device).unsqueeze(1)

    def adaptive_l2_loss(self, error):
        delta_sq = torch.mean(error**2, dim=-1).mean(dim=-1)
        w = 1.0 / (delta_sq + 1e-3).pow(0.5)
        return (w.detach() * delta_sq).mean()

    def _calculate_directional_loss(self, model, s1_batch, s2_batch):
        """新增: 用于计算单向损失的辅助函数"""
        B, N, D = s1_batch.shape; device = s1_batch.device
        t, r = self.sample_t_r(B, device)
        t_exp, r_exp = t.unsqueeze(-1), r.unsqueeze(-1)
        z_t = (1-t_exp)*s1_batch + t_exp*s2_batch; v_t = s2_batch - s1_batch
        
        def _model_call_wrapper(z, t, r):
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                return model(z, t, r)

        u_pred, dudt = torch.func.jvp(_model_call_wrapper, (z_t, t, r), (v_t, torch.ones_like(t), torch.zeros_like(r)))
        u_tgt = v_t - (t-r).unsqueeze(-1)*dudt; error = u_pred - u_tgt.detach()
        
        has_features = D > self.spatial_dim
        loss_s = self.adaptive_l2_loss(error[:,:,:self.spatial_dim])
        
        if has_features and self.lambda_feature > 0:
            loss_f = self.adaptive_l2_loss(error[:,:,self.spatial_dim:])
            total_loss = loss_s + self.lambda_feature * loss_f
            loss_f_item = loss_f.item()
        else:
            total_loss = loss_s
            loss_f_item = 0.0
        
        return total_loss, (error.detach()**2).mean(), loss_s.item(), loss_f_item

    def get_loss(self, model, s1_batch, s2_batch):
        """修改: get_loss现在支持双向计算"""
        # --- 计算前向损失 (P1 -> P2) ---
        loss_forward, mse_forward, loss_s_forward, loss_f_forward = self._calculate_directional_loss(model, s1_batch, s2_batch)

        if not self.bidirectional:
            return loss_forward, mse_forward, loss_s_forward, loss_f_forward

        # --- 如果启用，则计算反向损失 (P2 -> P1) ---
        loss_backward, mse_backward, loss_s_backward, loss_f_backward = self._calculate_directional_loss(model, s2_batch, s1_batch)

        # --- 合并损失 ---
        total_loss = loss_forward + loss_backward
        # 对于MSE和分项损失，我们取平均值用于日志记录
        total_mse = (mse_forward + mse_backward) / 2
        total_loss_s = (loss_s_forward + loss_s_backward) / 2
        total_loss_f = (loss_f_forward + loss_f_backward) / 2
        
        return total_loss, total_mse, total_loss_s, total_loss_f