# utils/visualization.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
import anndata as ad
from scipy.spatial import KDTree
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
import anndata as ad
from scipy.spatial import KDTree
import os
from matplotlib.colors import LightSource
import os # ✅ 新增导入 os 模块
def min_max_scale(features):
    min_vals=features.min(axis=0); max_vals=features.max(axis=0)
    range_vals=max_vals-min_vals; range_vals[range_vals==0]=1
    return (features - min_vals) / range_vals

@torch.no_grad()
def visualize_matching_flow(model, p1_data, p2_data, device, save_path="result_2d.png"):
    """(已修正) 2D可视化函数，统一所有子图的坐标轴范围"""
    output_dir = 'imgs'
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Creating it.")
        os.makedirs(output_dir)
    save_path = os.path.join(output_dir, save_path)
    SPACE_DIM = 2
    model.eval()
    s1 = p1_data.unsqueeze(0).to(device)
    B, N, D = s1.shape
    zeros, ones = torch.zeros(B, 1, device=device), torch.ones(B, 1, device=device)
    s2_pred = s1.squeeze(0) + model(s1, t=ones, r=zeros).squeeze(0)
    p1_cpu, p2_cpu, s2_pred_cpu = p1_data.cpu().numpy(), p2_data.cpu().numpy(), s2_pred.cpu().numpy()

    # --- 核心修订：特征处理部分 ---
    if D > SPACE_DIM:
        p1_features = p1_cpu[:, SPACE_DIM:]
        p2_features_true = p2_cpu[:, SPACE_DIM:]
        s2_pred_features = s2_pred_cpu[:, SPACE_DIM:]
        if p1_features.shape[1] > 3:
            print("Applying PCA to high-dimensional features for 2D visualization...")
            all_features = np.vstack([p1_features, p2_features_true, s2_pred_features])
            pca = PCA(n_components=3)
            all_features_pca = pca.fit_transform(all_features)
            all_features_scaled = min_max_scale(all_features_pca)
        else:
            all_features_scaled = min_max_scale(np.vstack([p1_features, p2_features_true, s2_pred_features]))
        p1_colors, p2_colors_true, s2_pred_colors = np.split(all_features_scaled, 3)
        p1_colors_valid = True
    else:
        # 没有特征，使用默认颜色
        print("No features detected for coloring, using default colors.")
        p1_colors = p2_colors_true = s2_pred_colors = 'blue'
        p1_colors_valid = False

    # --- 绘图部分 ---
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), dpi=120)
    plt.suptitle("PointMeanFlow: 2D Spatio-Feature Matching Analysis", fontsize=16)
    
    axes[0].scatter(p1_cpu[:,0], p1_cpu[:,1], c=p1_colors)
    axes[0].set_title("Source (P1)")
    axes[1].scatter(p2_cpu[:,0], p2_cpu[:,1], c=p2_colors_true)
    axes[1].set_title("Target (P2)")
    axes[2].scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], c=s2_pred_colors, marker='x', s=50)
    axes[2].scatter(p1_cpu[:,0], p1_cpu[:,1], c='lightgray', alpha=0.3, s=10)
    
    for i in range(0, N, max(1, N // 50)):
        arrow = FancyArrowPatch(p1_cpu[i, :2], s2_pred_cpu[i, :2], connectionstyle="arc3,rad=0.2", arrowstyle='->', shrinkA=5, shrinkB=5, mutation_scale=10, color='gray', linewidth=0.5, alpha=0.6)
        axes[2].add_patch(arrow)
    axes[2].set_title("Matching Flow")
    
    axes[3].scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], c=s2_pred_colors, marker='x', s=50)
    axes[3].set_title("Final Predicted State")
    
    # --- 统一2D坐标轴范围 ---
    all_coords = np.vstack([p1_cpu[:, :2], p2_cpu[:, :2], s2_pred_cpu[:, :2]])
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)
    padding = max(x_max - x_min, y_max - y_min) * 0.1
    
    for ax in axes:
        ax.set_xlim(x_min - padding, x_max + padding)
        ax.set_ylim(y_min - padding, y_max + padding)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, ls='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()
    print(f"2D Result visualization saved to {save_path}")

@torch.no_grad()
def visualize_matching_flow_3d(model, p1_data, p2_data, device, save_path="result_3d.png"):
    """(已修正和美化) 3D可视化函数，使用曲线流"""
    output_dir = 'imgs'
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Creating it.")
        os.makedirs(output_dir)
    save_path = os.path.join(output_dir, save_path)
    SPACE_DIM = 3
    model.eval()
    s1 = p1_data.unsqueeze(0).to(device)
    B, N, D = s1.shape
    zeros, ones = torch.zeros(B, 1, device=device), torch.ones(B, 1, device=device)

    with torch.no_grad():
        s2_pred = s1.squeeze(0) + model(s1, t=ones, r=zeros).squeeze(0)
        
    p1_cpu, p2_cpu, s2_pred_cpu = p1_data.cpu().numpy(), p2_data.cpu().numpy(), s2_pred.cpu().numpy()
    
    # --- 核心修订：特征处理部分 ---
    if D > SPACE_DIM:
        p1_features = p1_cpu[:, SPACE_DIM:]
        p2_features_true = p2_cpu[:, SPACE_DIM:]
        s2_pred_features = s2_pred_cpu[:, SPACE_DIM:]
        if p1_features.shape[1] > 3:
            print("Applying PCA to high-dimensional features for 3D visualization...")
            all_features = np.vstack([p1_features, p2_features_true, s2_pred_features])
            pca = PCA(n_components=3)
            all_features_pca = pca.fit_transform(all_features)
            all_features_scaled = min_max_scale(all_features_pca)
        else:
            all_features_scaled = min_max_scale(np.vstack([p1_features, p2_features_true, s2_pred_features]))
        p1_colors, p2_colors_true, s2_pred_colors = np.split(all_features_scaled, 3)
        p1_colors_valid = True
    else:
        # 没有特征，使用默认颜色
        print("No features detected for coloring, using default colors.")
        p1_colors = p2_colors_true = s2_pred_colors = 'blue'
        p1_colors_valid = False

    # --- 绘图部分 ---
    fig = plt.figure(figsize=(24, 6), dpi=150)
    plt.suptitle("PointMeanFlow: 3D High-Dimensional Feature Matching Analysis", fontsize=16)

    ax1 = fig.add_subplot(141, projection='3d')
    ax1.scatter(p1_cpu[:,0], p1_cpu[:,1], p1_cpu[:,2], c=p1_colors, s=25)
    ax1.set_title("Source (P1)")
    
    ax2 = fig.add_subplot(142, projection='3d')
    ax2.scatter(p2_cpu[:,0], p2_cpu[:,1], p2_cpu[:,2], c=p2_colors_true, s=25)
    ax2.set_title("Target (P2)")
    
    ax3 = fig.add_subplot(143, projection='3d')
    ax3.scatter(p1_cpu[:,0], p1_cpu[:,1], p1_cpu[:,2], c='lightgray', alpha=0.15, s=15, label='Source (Original)')
    ax3.scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], s2_pred_cpu[:,2], c=s2_pred_colors, marker='x', s=40, label='Predicted')
    
    step = max(1, N // 50) 
    for i in range(0, N, step):
        p1, p2 = p1_cpu[i, :3], s2_pred_cpu[i, :3]
        mid_point = (p1 + p2) / 2
        direction_vec = p2 - p1
        if np.all(direction_vec[:2] == 0):
            ortho_vec = np.cross(direction_vec, [1, 0, 0])
        else:
            ortho_vec = np.cross(direction_vec, [0, 0, 1])
        ortho_vec /= (np.linalg.norm(ortho_vec) + 1e-6)
        curve_magnitude = np.linalg.norm(direction_vec) * 0.3
        control_point = mid_point + ortho_vec * curve_magnitude
        t = np.linspace(0, 1, 20)
        curve_points = np.array([(1-v)**2 * p1 + 2*(1-v)*v * control_point + v**2 * p2 for v in t])
        ax3.plot(curve_points[:,0], curve_points[:,1], curve_points[:,2], color='gray', alpha=0.3, linewidth=0.8)
    
    ax3.set_title("Matching Flow")
    ax3.legend(loc='upper left', frameon=False, markerscale=1.5)
    
    ax4 = fig.add_subplot(144, projection='3d')
    ax4.scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], s2_pred_cpu[:,2], c=s2_pred_colors, marker='x', s=40)
    ax4.set_title("Final Predicted State")
    
    all_coords = np.vstack([p1_cpu[:, :3], p2_cpu[:, :3], s2_pred_cpu[:, :3]])
    mins, maxs = all_coords.min(axis=0), all_coords.max(axis=0)
    centers = (mins + maxs) / 2
    max_range = (maxs - mins).max() * 1.1 
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_xlim(centers[0] - max_range / 2, centers[0] + max_range / 2)
        ax.set_ylim(centers[1] - max_range / 2, centers[1] + max_range / 2)
        ax.set_zlim(centers[2] - max_range / 2, centers[2] + max_range / 2)
        ax.view_init(elev=20, azim=120)
        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.grid(True, ls='--', alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()
    print(f"3D Result visualization saved to {save_path}")
    
    
# utils/visualization.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
import anndata as ad
from scipy.spatial import KDTree
import os # ✅ 新增导入 os 模块

# (min_max_scale, 可视化函数等保持不变)
# ...

@torch.no_grad()
def save_matched_predictions_as_adata(
    p1_original, p2_original, s2_predicted,
    spatial_dim, feature_dim,
    output_dir="prediction_results" # ✅ 参数从 output_prefix 改为 output_dir
):
    """
    将模型预测和最近邻匹配结果分别保存为两个 AnnData (.h5ad) 文件。

    参数:
    output_dir (str): 用于保存输出文件的文件夹路径。如果不存在，将被自动创建。
    ... (其他参数不变)
    """
    # ✅ 核心修改：检查并创建输出文件夹
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Creating it.")
        os.makedirs(output_dir)

    print(f"Saving matched predictions to directory: {output_dir}")

    # --- Part 1: 保存 P1 的直接预测结果 ---
    # 使用 os.path.join 来构建跨平台兼容的路径
    p1_save_path = os.path.join(output_dir, "p1_pred.h5ad")

    p1_spatial = p1_original[:, :spatial_dim]
    p1_features = p1_original[:, spatial_dim:] if feature_dim > 0 else np.zeros((p1_original.shape[0], 1))

    pred_spatial = s2_predicted[:, :spatial_dim]
    pred_features = s2_predicted[:, spatial_dim:] if feature_dim > 0 else None

    adata_p1 = ad.AnnData(X=p1_features)
    adata_p1.obsm['spatial'] = p1_spatial
    adata_p1.obsm['match_spatial'] = pred_spatial
    if pred_features is not None:
        adata_p1.layers['predict'] = pred_features

    adata_p1.write_h5ad(p1_save_path)
    print(f"Successfully saved p1 prediction data to {p1_save_path}")

    # --- Part 2: 查找 P2 的唯一最近邻并保存 ---
    p2_save_path = os.path.join(output_dir, "p2_matched.h5ad")

    # (后续的 KDTree 和唯一匹配逻辑保持完全不变)
    p2_spatial = p2_original[:, :spatial_dim]
    tree = KDTree(p2_spatial)
    dist, p2_indices = tree.query(pred_spatial, k=1)
    unique_p2_indices, counts = np.unique(p2_indices, return_counts=True)
    conflicted_indices = unique_p2_indices[counts > 1]
    final_p1_to_p2_map = p2_indices.copy()
    used_p2_indices = set()
    is_conflicted = np.isin(p2_indices, conflicted_indices)
    for i in range(len(p2_indices)):
        if not is_conflicted[i]:
            used_p2_indices.add(p2_indices[i])
    for p2_idx in conflicted_indices:
        competing_p1_indices = np.where(p2_indices == p2_idx)[0]
        competing_dists = dist[competing_p1_indices]
        winner_p1_idx = competing_p1_indices[np.argmin(competing_dists)]
        used_p2_indices.add(p2_idx)
        loser_p1_indices = np.setdiff1d(competing_p1_indices, [winner_p1_idx])
        if len(loser_p1_indices) > 0:
            k_neighbors = min(10, len(p2_original))
            if k_neighbors > 0:
                 _, potential_matches = tree.query(pred_spatial[loser_p1_indices], k=k_neighbors)
                 if potential_matches.ndim == 1:
                     potential_matches = potential_matches.reshape(-1, k_neighbors)

                 for i, p1_idx in enumerate(loser_p1_indices):
                     found_match = False
                     for p2_match_idx in potential_matches[i]:
                         if p2_match_idx not in used_p2_indices:
                             final_p1_to_p2_map[p1_idx] = p2_match_idx
                             used_p2_indices.add(p2_match_idx)
                             found_match = True
                             break
                     if not found_match:
                         final_p1_to_p2_map[p1_idx] = -1
            else:
                for p1_idx in loser_p1_indices:
                    final_p1_to_p2_map[p1_idx] = -1


    valid_matches = final_p1_to_p2_map != -1
    matched_indices_in_p2 = final_p1_to_p2_map[valid_matches]
    matched_p2_data = p2_original[matched_indices_in_p2]
    
    matched_spatial = matched_p2_data[:, :spatial_dim]
    matched_features = matched_p2_data[:, spatial_dim:] if feature_dim > 0 else np.zeros((len(matched_p2_data), 1))

    adata_p2 = ad.AnnData(X=np.full((p1_original.shape[0], matched_features.shape[1]), np.nan),
                          obsm={'spatial': np.full((p1_original.shape[0], spatial_dim), np.nan)})
    adata_p2.X[valid_matches, :] = matched_features
    adata_p2.obsm['spatial'][valid_matches, :] = matched_spatial
    
    adata_p2.write_h5ad(p2_save_path)
    print(f"Successfully saved p2 matched data to {p2_save_path}")
    
    
    
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from matplotlib.colors import LightSource
import os

# Helper function for scaling features (assuming it's defined elsewhere)
def min_max_scale(X):
    min_vals = np.min(X, axis=0)
    max_vals = np.max(X, axis=0)
    return (X - min_vals) / (max_vals - min_vals + 1e-6)
@torch.no_grad()
def visualize_baseline_2d_baseline(p1_data, p2_data, s2_pred_cpu, save_path="result_2d.png"):
    """
    Revised 2D visualization function for baseline methods.
    It takes the pre-computed transformed point cloud s2_pred_cpu.
    """
    output_dir = 'imgs'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    save_path = os.path.join(output_dir, save_path)
    
    SPACE_DIM = 2
    p1_cpu = p1_data.cpu().numpy()
    p2_cpu = p2_data.cpu().numpy()
    
    # --- 核心修订：特征处理部分 ---
    n1 = p1_cpu.shape[0]
    n2 = p2_cpu.shape[0]
    D = p1_cpu.shape[1]
    
    if D > SPACE_DIM:
        p1_features = p1_cpu[:, SPACE_DIM:]
        p2_features_true = p2_cpu[:, SPACE_DIM:]
        s2_pred_features = s2_pred_cpu[:, SPACE_DIM:]
        
        if p1_features.shape[1] > 3:
            print("Applying PCA to high-dimensional features for 2D visualization...")
            all_features = np.vstack([p1_features, p2_features_true, s2_pred_features])
            pca = PCA(n_components=3)
            all_features_pca = pca.fit_transform(all_features)
            all_features_scaled = min_max_scale(all_features_pca)
        else:
            all_features_scaled = min_max_scale(np.vstack([p1_features, p2_features_true, s2_pred_features]))
        
        p1_colors = all_features_scaled[:n1]
        p2_colors_true = all_features_scaled[n1:n1 + n2]
        s2_pred_colors = all_features_scaled[n1 + n2:]
    else:
        # 没有特征，使用默认颜色
        print("No features detected for coloring, using default colors.")
        p1_colors = 'blue'
        p2_colors_true = 'red'
        s2_pred_colors = 'green'
    
    # --- 绘图部分 ---
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), dpi=120)
    plt.suptitle("Baseline Matching: 2D Spatio-Feature Analysis", fontsize=16)
    
    axes[0].scatter(p1_cpu[:,0], p1_cpu[:,1], c=p1_colors)
    axes[0].set_title("Source (P1)")
    
    axes[1].scatter(p2_cpu[:,0], p2_cpu[:,1], c=p2_colors_true)
    axes[1].set_title("Target (P2)")
    
    axes[2].scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], c=s2_pred_colors, marker='x', s=50)
    axes[2].scatter(p1_cpu[:,0], p1_cpu[:,1], c='lightgray', alpha=0.3, s=10)
    
    N = p1_cpu.shape[0]
    for i in range(0, N, 20):
        arrow = FancyArrowPatch(p1_cpu[i, :2], s2_pred_cpu[i, :2], 
                                connectionstyle="arc3,rad=0.2", arrowstyle='->', 
                                shrinkA=5, shrinkB=5, mutation_scale=10, 
                                color='gray', linewidth=0.5, alpha=0.6)
        axes[2].add_patch(arrow)
    axes[2].set_title("Matching Flow")
    
    axes[3].scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], c=s2_pred_colors, marker='x', s=50)
    axes[3].set_title("Final Predicted State")
    
    # --- 统一2D坐标轴范围 ---
    all_coords = np.vstack([p1_cpu[:, :2], p2_cpu[:, :2], s2_pred_cpu[:, :2]])
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)
    padding = max(x_max - x_min, y_max - y_min) * 0.1
    
    for ax in axes:
        ax.set_xlim(x_min - padding, x_max + padding)
        ax.set_ylim(y_min - padding, y_max + padding)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, ls='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()
    print(f"2D Result visualization saved to {save_path}")

@torch.no_grad()
def visualize_baseline_3d_baseline(p1_data, p2_data, s2_pred_cpu, save_path="result_3d.png"):
    """
    Revised 3D visualization function for baseline methods.
    It takes the pre-computed transformed point cloud s2_pred_cpu.
    """
    output_dir = 'imgs'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    save_path = os.path.join(output_dir, save_path)
    
    SPACE_DIM = 3
    p1_cpu = p1_data.cpu().numpy()
    p2_cpu = p2_data.cpu().numpy()

    # --- 核心修订：特征处理部分 ---
    n1 = p1_cpu.shape[0]
    n2 = p2_cpu.shape[0]
    D = p1_cpu.shape[1]
    
    if D > SPACE_DIM:
        p1_features = p1_cpu[:, SPACE_DIM:]
        p2_features_true = p2_cpu[:, SPACE_DIM:]
        s2_pred_features = s2_pred_cpu[:, SPACE_DIM:]
        
        if p1_features.shape[1] > 3:
            print("Applying PCA to high-dimensional features for 3D visualization...")
            all_features = np.vstack([p1_features, p2_features_true, s2_pred_features])
            pca = PCA(n_components=3)
            all_features_pca = pca.fit_transform(all_features)
            all_features_scaled = min_max_scale(all_features_pca)
        else:
            all_features_scaled = min_max_scale(np.vstack([p1_features, p2_features_true, s2_pred_features]))
        
        p1_colors = all_features_scaled[:n1]
        p2_colors_true = all_features_scaled[n1:n1 + n2]
        s2_pred_colors = all_features_scaled[n1 + n2:]
    else:
        # 没有特征，使用默认颜色
        print("No features detected for coloring, using default colors.")
        p1_colors = 'blue'
        p2_colors_true = 'red'
        s2_pred_colors = 'green'
    
    # --- 绘图部分 ---
    fig = plt.figure(figsize=(24, 6), dpi=150)
    plt.suptitle("Baseline Matching: 3D High-Dimensional Feature Analysis", fontsize=16)

    ax1 = fig.add_subplot(141, projection='3d')
    ax1.scatter(p1_cpu[:,0], p1_cpu[:,1], p1_cpu[:,2], c=p1_colors, s=25)
    ax1.set_title("Source (P1)")
    
    ax2 = fig.add_subplot(142, projection='3d')
    ax2.scatter(p2_cpu[:,0], p2_cpu[:,1], p2_cpu[:,2], c=p2_colors_true, s=25)
    ax2.set_title("Target (P2)")
    
    ax3 = fig.add_subplot(143, projection='3d')
    ax3.scatter(p1_cpu[:,0], p1_cpu[:,1], p1_cpu[:,2], c='lightgray', alpha=0.15, s=15, label='Source (Original)')
    ax3.scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], s2_pred_cpu[:,2], c=s2_pred_colors, marker='x', s=40, label='Predicted')
    
    N = p1_cpu.shape[0]
    step = max(1, N // 50) 
    for i in range(0, N, step):
        p1, p2 = p1_cpu[i, :3], s2_pred_cpu[i, :3]
        mid_point = (p1 + p2) / 2
        direction_vec = p2 - p1
        if np.all(direction_vec[:2] == 0):
            ortho_vec = np.cross(direction_vec, [1, 0, 0])
        else:
            ortho_vec = np.cross(direction_vec, [0, 0, 1])
        ortho_vec /= (np.linalg.norm(ortho_vec) + 1e-6)
        curve_magnitude = np.linalg.norm(direction_vec) * 0.3
        control_point = mid_point + ortho_vec * curve_magnitude
        t = np.linspace(0, 1, 20)
        curve_points = np.array([(1-v)**2 * p1 + 2*(1-v)*v * control_point + v**2 * p2 for v in t])
        ax3.plot(curve_points[:,0], curve_points[:,1], curve_points[:,2], color='gray', alpha=0.3, linewidth=0.8)
    
    ax3.set_title("Matching Flow")
    ax3.legend(loc='upper left', frameon=False, markerscale=1.5)
    
    ax4 = fig.add_subplot(144, projection='3d')
    ax4.scatter(s2_pred_cpu[:,0], s2_pred_cpu[:,1], s2_pred_cpu[:,2], c=s2_pred_colors, marker='x', s=40)
    ax4.set_title("Final Predicted State")
    
    all_coords = np.vstack([p1_cpu[:, :3], p2_cpu[:, :3], s2_pred_cpu[:, :3]])
    mins, maxs = all_coords.min(axis=0), all_coords.max(axis=0)
    centers = (mins + maxs) / 2
    max_range = (maxs - mins).max() * 1.1 
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_xlim(centers[0] - max_range / 2, centers[0] + max_range / 2)
        ax.set_ylim(centers[1] - max_range / 2, centers[1] + max_range / 2)
        ax.set_zlim(centers[2] - max_range / 2, centers[2] + max_range / 2)
        ax.view_init(elev=20, azim=120)
        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.grid(True, ls='--', alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()
    print(f"3D Result visualization saved to {save_path}")
