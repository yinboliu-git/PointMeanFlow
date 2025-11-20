# PointMeanFlow: One-step Spatio-Feature Point Cloud Matching via Mean Flow

This repository contains the official PyTorch implementation for PointMeanFlow, a novel method for one-step, high-fidelity, non-rigid point cloud registration with high-dimensional features.

Our work introduces the concept of **Mean Flows** from generative modeling to the domain of point cloud correspondence, enabling rapid and accurate matching without the need for large pre-trained datasets.

![Visualization Result](imgs/result_sample_feature.png)  ## Core Idea

This 3D visualization provides a comprehensive view of the final registered point cloud, showcasing the accuracy of the spatial transformation.

![3D Visualization Result](imgs/result_3d.png)

PointMeanFlow leverages a powerful **Point Swin Transformer** architecture to learn the "average velocity" required to transform a source point cloud (with both spatial and feature attributes) into a target point cloud in a single step. This instance-optimization approach achieves highly accurate, topology-aware matching for complex deformations.
## run
python  main.py --p1_path "/home/nas2/biod/liuyinbo/whuserver/spaVAE-61server/src/data/2DAlignData/MouseBrain/adata_slice0.h5ad" --p2_path "/home/nas2/biod/liuyinbo/whuserver/spaVAE-61server/src/data/2DAlignData/MouseBrain/adata_slice1.h5ad" --epochs 1000 --output_dir ./output/output_ry --device cuda:5 --has_features

python  main.py --p1_path "./data/adata_slice0.h5ad" --p2_path "./data/adata_slice1.h5ad" --output_dir ./output/output_ry --device cuda:5 --epoch=1000
## Project Structure