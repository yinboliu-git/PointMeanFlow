# utils/data_handler.py
import numpy as np
import torch
from scipy.linalg import block_diag
import anndata as ad
import pandas as pd

# --- 模拟数据生成函数 ---
def get_ellipse_curvature(theta, a, b):
    num = a * b
    den = ((a * np.sin(theta))**2 + (b * np.cos(theta))**2)**1.5
    return num / den

def generate_data_smooth_transform(num_points=500, feature_dim=3, noise_std=0.02):
    if feature_dim < 3: raise ValueError("feature_dim for 2D simulation must be at least 3.")
    print(f"Generating 2D simulation data with {feature_dim}-dimensional features...")
    
    # --- P2 (Target) is generated with the full number of points ---
    theta_p2 = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    r_circle = 1.0; x2, y2 = r_circle * np.cos(theta_p2 + np.pi/2), r_circle * np.sin(theta_p2 + np.pi/2)
    p2_space = np.vstack((x2, y2)).T + np.random.randn(num_points, 2) * noise_std
    
    # --- P1 (Source) is generated with full points first, then downsampled ---
    theta_p1 = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    a, b = 2.0, 0.5; x1_full, y1_full = a * np.cos(theta_p1), b * np.sin(theta_p1)
    
    # --- Base features for both point clouds ---
    f1_base_full = np.zeros((num_points, 3))
    f1_base_full[:, 0] = get_ellipse_curvature(theta_p1, a, b)
    f1_base_full[:, 1] = x1_full / a
    f1_base_full[:, 2] = y1_full / b
    
    f2_base = np.zeros((num_points, 3))
    f2_base[:, 0] = 1.0 / r_circle
    f2_base[:, 1] = -f1_base_full[:, 2]
    f2_base[:, 2] = f1_base_full[:, 1]
    
    # --- High-dimensional feature generation ---
    p1_features_full = [f1_base_full]
    if feature_dim > 3:
        for i in range(feature_dim - 3):
            new_feat = np.cos((i + 2) * theta_p1) if i % 2 == 0 else np.sin((i + 2) * theta_p1)
            p1_features_full.append(new_feat[:, np.newaxis])
    p1_features_full = np.hstack(p1_features_full)

    p2_features = [f2_base]
    if feature_dim > 3:
        for i in range(feature_dim - 3): p2_features.append(-p1_features_full[:, 3+i, np.newaxis])
    p2_features = np.hstack(p2_features)

    # --- ✅ 核心修改：模拟点云消亡 (p1比p2少50个点) ---
    num_p1_points = num_points - 50
    if num_p1_points <= 0:
        raise ValueError("num_points must be greater than 50 to simulate imbalance.")
    
    # 创建一个随机索引来对 p1 进行下采样
    p1_indices = np.random.choice(num_points, num_p1_points, replace=False)
    p1_space = (np.vstack((x1_full, y1_full)).T + np.random.randn(num_points, 2) * noise_std)[p1_indices]
    p1_features = p1_features_full[p1_indices]
    print(f"Simulating imbalance: p1 has {num_p1_points} points, p2 has {num_points} points.")

    # --- Combine and convert to tensor ---
    p1_combined = np.hstack((p1_space, p1_features))
    p2_combined = np.hstack((p2_space, p2_features))
    return torch.tensor(p1_combined, dtype=torch.float32), torch.tensor(p2_combined, dtype=torch.float32)

def generate_complex_data(num_points=3000, feature_dim=10, noise_std=0.01):
    """
    Generates a complex simulation dataset with non-trivial topology and features.
    
    Args:
        num_points (int): The number of points for the target point cloud (p2).
        feature_dim (int): The dimension of the features. Must be >= 2.
        noise_std (float): Standard deviation of the Gaussian noise.
    
    Returns:
        tuple: A tuple of torch tensors (p1_data, p2_data).
    """
    if feature_dim < 2:
        raise ValueError("feature_dim for complex simulation must be at least 2.")
    print(f"Generating complex 3D simulation data with {feature_dim}-dimensional features...")

    # --- 1. Define base parameters for both point clouds ---
    t_full = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    
    # Non-uniform sampling: denser sampling at the trefoil knot's crossings
    # For trefoil, the crossings are roughly at t = pi/2 and 3*pi/2
    # This non-linear transformation 'compresses' t around these points
    t_p1 = np.sin(t_full) + 0.5 * t_full
    t_p1 = (t_p1 - t_p1.min()) / (t_p1.max() - t_p1.min()) * 2 * np.pi

    # --- 2. Generate P1 (Trefoil Knot) ---
    x1, y1, z1 = _trefoil_knot(t_p1)
    p1_space_full = np.vstack((x1, y1, z1)).T
    
    # Add geometric features (curvature, torsion)
    p1_curvature, p1_torsion = _calculate_curvature_and_torsion(x1, y1, z1)
    p1_geom_features = np.vstack((p1_curvature, p1_torsion)).T

    # Generate high-dimensional, non-trivial features
    p1_base_features = [p1_geom_features]
    if feature_dim > 2:
        for i in range(feature_dim - 2):
            new_feat = np.sin( (i+1) * t_p1 + np.pi / (i+2) )
            p1_base_features.append(new_feat[:, np.newaxis])
    p1_features_full = np.hstack(p1_base_features)

    # --- 3. Generate P2 (Figure Eight) ---
    x2, y2, z2 = _figure_eight(t_full)
    p2_space = np.vstack((x2, y2, z2)).T
    
    p2_features = np.zeros((num_points, feature_dim))
    # A simple but non-trivial mapping from p1 features to p2 features
    p2_features[:, 0] = np.sin(p1_features_full[:, 0]) # Curvature mapping
    p2_features[:, 1] = np.cos(p1_features_full[:, 1]) # Torsion mapping
    if feature_dim > 2:
        p2_features[:, 2:] = np.flip(p1_features_full[:, 2:], axis=1) # Reverse high-dim features

    # --- 4. Simulate missing points in P1 ---
    num_p1_points = int(num_points * 0.9) # Drop 10% of points
    p1_indices = np.random.choice(num_points, num_p1_points, replace=False)
    p1_space = p1_space_full[p1_indices]
    p1_features = p1_features_full[p1_indices]
    
    print(f"Simulating imbalance: p1 has {num_p1_points} points, p2 has {num_points} points.")

    # --- 5. Add noise and combine ---
    p1_space += np.random.randn(*p1_space.shape) * noise_std
    p1_features += np.random.randn(*p1_features.shape) * noise_std
    p2_space += np.random.randn(*p2_space.shape) * noise_std
    p2_features += np.random.randn(*p2_features.shape) * noise_std
    
    p1_combined = np.hstack((p1_space, p1_features))
    p2_combined = np.hstack((p2_space, p2_features))
    
    return torch.tensor(p1_combined, dtype=torch.float32), torch.tensor(p2_combined, dtype=torch.float32)
import numpy as np
import torch

def _spiral(t, a=0.1, b=0.2):
    """Generates a logarithmic spiral."""
    r = a * np.exp(b * t)
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def _heart(t):
    """Generates a heart curve."""
    x = 16 * np.sin(t)**3
    y = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
    return x, y

def _calculate_2d_curvature_and_angle(x, y):
    """Calculates local curvature and tangent angle for a 2D curve."""
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    
    # Tangent angle
    angles = np.arctan2(dy, dx)
    
    # Curvature (κ = (x'y'' - y'x'') / (x'^2 + y'^2)^1.5)
    numerator = dx * ddy - dy * ddx
    denominator = (dx**2 + dy**2)**1.5
    curvature = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    return curvature, angles
import numpy as np
import torch

def _heart(t):
    """Generates a heart curve."""
    x = 16 * np.sin(t)**3
    y = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
    return x, y

def generate_data_smooth_transform_old(num_points=1500, feature_dim=10, noise_std=0.01):
    """
    Generates a 2D simulation dataset with random noise (p1) as source and a
    heart shape (p2) as target.

    Args:
        num_points (int): The number of points for the target point cloud (p2).
        feature_dim (int): The dimension of the features.
        noise_std (float): Standard deviation of the Gaussian noise.
    
    Returns:
        tuple: A tuple of torch tensors (p1_data, p2_data).
    """
    print(f"Generating 2D simulation data from random noise to a heart shape...")
    
    # --- 1. Generate P2 (Target) as a Heart Curve ---
    t_full = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x2, y2 = _heart(t_full)
    p2_space = np.vstack((x2, y2)).T
    
    # Generate P2's features
    p2_features = np.random.randn(num_points, feature_dim)
    
    # --- 2. Generate P1 (Source) as Random Noise ---
    # 定义噪声的分布范围，使其能够覆盖目标心形
    x_range = p2_space[:, 0].max() - p2_space[:, 0].min()
    y_range = p2_space[:, 1].max() - p2_space[:, 1].min()
    x_center = p2_space[:, 0].mean()
    y_center = p2_space[:, 1].mean()

    # 模拟点云缺失，P1的点数少于P2
    num_p1_points = int(num_points * 0.9) # 移除 10% 的点
    
    # 随机生成 P1 的空间坐标，使其分布在一个矩形区域内
    p1_space = np.random.rand(num_p1_points, 2)
    p1_space[:, 0] = p1_space[:, 0] * x_range + p2_space[:, 0].min()
    p1_space[:, 1] = p1_space[:, 1] * y_range + p2_space[:, 1].min()

    # 随机生成 P1 的特征
    p1_features = np.random.randn(num_p1_points, feature_dim)

    print(f"Simulating imbalance: p1 has {num_p1_points} points, p2 has {num_points} points.")

    # --- 3. 添加噪声并合并 ---
    p1_space += np.random.randn(*p1_space.shape) * noise_std
    p1_features += np.random.randn(*p1_features.shape) * noise_std
    p2_space += np.random.randn(*p2_space.shape) * noise_std
    p2_features += np.random.randn(*p2_features.shape) * noise_std
    
    p1_combined = np.hstack((p1_space, p1_features))
    p2_combined = np.hstack((p2_space, p2_features))
    
    return torch.tensor(p1_combined, dtype=torch.float32), torch.tensor(p2_combined, dtype=torch.float32)

# --- 使用示例 ---
# p1_data, p2_data = generate_complex_data_2d(num_points=1500, feature_dim=10)
# print(f"Generated p1 data shape: {p1_data.shape}")
# print(f"Generated p2 data shape: {p2_data.shape}")

def generate_data_high_dim_3d(num_points=800, feature_dim=10, noise_std=0.03):
    print(f"Generating 3D simulation data with {feature_dim}-dimensional features...")

    # --- Generate full point cloud data first ---
    vec_full = np.random.randn(num_points, 3)
    vec_full /= np.linalg.norm(vec_full, axis=1)[:, np.newaxis]
    
    # --- P2 (Target) data ---
    radius_sphere = 1.5
    p2_space = vec_full * radius_sphere + np.random.randn(num_points, 3) * noise_std
    
    # --- P1 (Source) data ---
    radii_ellipsoid = np.array([2.5, 1.5, 1.0])
    p1_space_full = vec_full * radii_ellipsoid + np.random.randn(num_points, 3) * noise_std
    
    # --- Feature generation for both ---
    x_full, y_full, z_full = vec_full[:, 0], vec_full[:, 1], vec_full[:, 2]
    theta_sph_full, phi_full = np.arccos(z_full), np.arctan2(y_full, x_full)
    
    p1_features_full = np.zeros((num_points, feature_dim))
    for i in range(feature_dim // 2):
        p1_features_full[:, 2*i] = np.sin((i + 1) * theta_sph_full) * np.cos((i + 1) * phi_full)
        p1_features_full[:, 2*i + 1] = np.sin((i + 1) * theta_sph_full) * np.sin((i + 1) * phi_full)
    if feature_dim % 2 != 0: p1_features_full[:, -1] = np.cos(theta_sph_full)
    
    rot_2d = lambda angle: np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    blocks = [rot_2d(np.pi / (i + 2)) for i in range(feature_dim // 2)]
    if feature_dim % 2 != 0: blocks.append(np.array([[1.0]]))
    transform_matrix = block_diag(*blocks)
    p2_features = (transform_matrix @ p1_features_full.T).T

    # --- ✅ 核心修改：模拟点云消亡 (p1比p2少50个点) ---
    num_p1_points = num_points - 50
    if num_p1_points <= 0:
        raise ValueError("num_points must be greater than 50 to simulate imbalance.")
        
    p1_indices = np.random.choice(num_points, num_p1_points, replace=False)
    p1_space = p1_space_full[p1_indices]
    p1_features = p1_features_full[p1_indices]
    print(f"Simulating imbalance: p1 has {num_p1_points} points, p2 has {num_points} points.")

    # --- Combine and convert to tensor ---
    p1_combined = np.hstack((p1_space, p1_features))
    p2_combined = np.hstack((p2_space, p2_features))
    return torch.tensor(p1_combined, dtype=torch.float32), torch.tensor(p2_combined, dtype=torch.float32)

# --- (AnnData 加载与处理模块保持不变) ---
def load_adata_to_tensor(adata_path, has_features=True):
    """
    从 .h5ad 文件加载数据，并将其转换为模型所需的PyTorch Tensor。
    """
    print(f"Loading data from: {adata_path}")
    try:
        adata = ad.read_h5ad(adata_path)
    except Exception as e:
        print(f"Error reading AnnData file: {e}")
        return None, None, None
        
    if 'spatial' not in adata.obsm:
        raise KeyError("AnnData object must have 'spatial' key in .obsm")
    spatial_coords = adata.obsm['spatial'].astype(np.float32)
    spatial_dim = spatial_coords.shape[1]
    
    if has_features:
        if adata.X is None:
            print("Warning: `has_features` is True, but adata.X is empty. Proceeding without features.")
            features = None
            feature_dim = 0
            data_combined = spatial_coords
        else:
            features = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
            features = features.astype(np.float32)
            feature_dim = features.shape[1]
            print(f"Found {spatial_dim}D spatial coordinates and {feature_dim}D features.")
            data_combined = np.hstack((spatial_coords, features))
    else:
        feature_dim = 0
        print(f"Found {spatial_dim}D spatial coordinates. No features will be used.")
        data_combined = spatial_coords
        
    data_tensor = torch.tensor(data_combined, dtype=torch.float32)
    return data_tensor, spatial_dim, feature_dim

def normalize_point_cloud(p):
    """
    对单个点云进行标准化 (mean=0, std=1)。
    """
    mean = p.mean(dim=0)
    std = p.std(dim=0)
    std[std == 0] = 1.0  # 避免除以零
    p_norm = (p - mean) / std
    return p_norm, mean, std