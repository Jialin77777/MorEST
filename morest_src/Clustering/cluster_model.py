import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MiniBatchKMeans, MeanShift, OPTICS, SpectralClustering, BisectingKMeans, AffinityPropagation
import os

def perform_clustering(data, sp_data, clustering_method = 'agglomerative',
                       n_clusters = 8,):
    features = data.values

    # 选择聚类算法
    if clustering_method == 'kmeans':
        cluster = KMeans(n_clusters=n_clusters, random_state=42)
    elif clustering_method == 'agglomerative':
        cluster = AgglomerativeClustering(n_clusters=n_clusters)
    elif clustering_method == 'bisecting_kmeans':
        cluster = BisectingKMeans(n_clusters=n_clusters, random_state=42)
    # elif clustering_method == 'agglomerative_average':
    #     cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage='average')
    # elif clustering_method == 'agglomerative_single':
    #     cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage='single')
    elif clustering_method == 'mini_batch_kmeans':
        cluster = MiniBatchKMeans(n_clusters=n_clusters, random_state=42)
    elif clustering_method == 'affinity_propagation':
        cluster = AffinityPropagation(random_state=42)
    elif clustering_method == 'dbscan':
        cluster = DBSCAN(eps=0.5, min_samples=5)
    elif clustering_method == 'mean_shift':
        cluster = MeanShift()
    elif clustering_method == 'optics':
        cluster = OPTICS(min_samples=5, eps=0.5)
    elif clustering_method == 'spectral':
        cluster = SpectralClustering(n_clusters=n_clusters, random_state=42, n_jobs=-1)
    else:
        raise ValueError("Unsupported clustering method. Use 'kmeans' or 'agglomerative'.")

    # 执行聚类
    cluster.fit(features)
    labels = cluster.labels_
    data = data.copy()
    data['label'] = labels

    cell_loc = sp_data.uns['cell_locations'].copy()
    if 'cell_index' not in cell_loc.columns:
        raise ValueError("sp_data.uns['cell_locations'] 需要包含列 'cell_index'。")

    # 对齐索引并写入统一列名 image_type
    cell_loc['cell_index'] = cell_loc['cell_index'].astype(str)
    data.index = data.index.astype(str)
    label_map = data['label'].to_dict()
    cell_loc['image_type'] = cell_loc['cell_index'].map(label_map)

    sp_data.uns['cell_locations'] = cell_loc
    return sp_data



def plot_cluster(sp_adata, output_path, cl_key='cell_locations', label_col='image_type'):

    if cl_key not in sp_adata.uns:
        raise KeyError(f"sp_adata.uns 缺少 '{cl_key}'。")
    df = sp_adata.uns[cl_key].copy()

    # 基本字段检查
    for col in ['cell_index', 'x', 'y']:
        if col not in df.columns:
            raise ValueError(f"sp_adata.uns['{cl_key}'] 缺少列 '{col}'。")
    # 允许后向兼容：若没有 image_type，但有 image_cluster，则用后者
    if label_col not in df.columns:
        if 'image_cluster' in df.columns:
            label_col = 'image_cluster'
        else:
            raise ValueError(f"sp_adata.uns['{cl_key}'] 缺少聚类列 '{label_col}'，请先写入聚类结果。")

    # 仅保留有聚类标签的点
    df = df[~df[label_col].isna()].copy()
    if df.empty:
        raise ValueError("没有可绘制的聚类点（全部为 NaN）。")
    df[label_col] = df[label_col].astype(int)

    pos_clusters = sorted([c for c in df[label_col].unique() if c >= 0])
    num_clusters = len(pos_clusters)

    plt.figure(figsize=(10, 8))

    if num_clusters > 0:
        colors = plt.cm.get_cmap('tab10', num_clusters)
        for i, cid in enumerate(pos_clusters):
            sub = df[df[label_col] == cid]
            if sub.empty:
                continue
            plt.scatter(sub['x'], -sub['y'], label=f'Cluster {cid}',
                        color=colors(i), s=4, alpha=0.8)

    if (-1 in df[label_col].unique()):
        noise = df[df[label_col] == -1]
        if not noise.empty:
            plt.scatter(noise['x'], -noise['y'], label='Noise (-1)',
                        color='gray', s=4, alpha=0.6)

    plt.legend(title="Cluster", loc='upper right', frameon=True)
    plt.title("Cluster Visualization")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.axis("equal")
    plt.show()
    os.makedirs(output_path, exist_ok=True)
    out_file = os.path.join(output_path, 'Clustering.pdf')
    plt.savefig(out_file, bbox_inches='tight', dpi=300)
    return out_file



def plot_cluster_all(sp_adata, output_path, label_col='image_type'):
    """
    直接使用 sp_adata.uns['cell_locations_all'] 中的聚类列 label_col 作图。
    支持 -1 噪声簇（灰色），其余簇按 tab10 配色。
    """
    

    if 'cell_locations_real' not in sp_adata.uns:
        raise ValueError("sp_adata.uns 缺少 'cell_locations_real'。")
    cell_locations_df = sp_adata.uns['cell_locations_real'].copy()

    # 基本字段检查
    for col in ['cell_index', 'x', 'y']:
        if col not in cell_locations_df.columns:
            raise ValueError(f"sp_adata.uns['cell_locations_real'] 缺少列 '{col}'。")
    if label_col not in cell_locations_df.columns:
        raise ValueError(f"sp_adata.uns['cell_locations_real'] 缺少聚类列 '{label_col}'，请先写入聚类结果。")

    # 仅保留有聚类标签的点
    df = cell_locations_df[~cell_locations_df[label_col].isna()].copy()
    if df.empty:
        raise ValueError("没有可绘制的聚类点（全部为 NaN）。")

    # 转为整数标签（兼容 DBSCAN 的 -1）
    df[label_col] = df[label_col].astype(int)

    # 统计常规簇（>=0）并排序
    pos_clusters = sorted([c for c in df[label_col].unique() if c >= 0])
    num_clusters = len(pos_clusters)

    plt.figure(figsize=(10, 8))

    # 常规簇配色
    if num_clusters > 0:
        colors = plt.cm.get_cmap('tab10', num_clusters)
        for i, cid in enumerate(pos_clusters):
            sub = df[df[label_col] == cid]
            if sub.empty:
                continue
            plt.scatter(
                sub['x'],
                -sub['y'],              # 维持与原图一致的方向
                label=f'Cluster {cid}',
                color=colors(i),
                s=2,
                alpha=0.8
            )

    # 噪声簇（-1）灰色
    if (-1 in df[label_col].unique()):
        noise = df[df[label_col] == -1]
        if not noise.empty:
            plt.scatter(
                noise['x'],
                -noise['y'],
                label='Noise (-1)',
                color='gray',
                s=2,
                alpha=0.6
            )

    plt.legend(title="Cluster", loc='upper right', frameon=True)
    plt.title("Cluster Visualization")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.axis("equal")
    plt.show()
    os.makedirs(output_path, exist_ok=True)
    out_file = os.path.join(output_path, 'Clustering_all.pdf')
    plt.savefig(out_file, bbox_inches='tight', dpi=300)
    return out_file

    
    
    

    
    
    
    
    # image_features_index = sp_data.uns['cell_locations'].cell_index
    # valid_indices = [idx for idx in image_features_index if idx in data.index]
    # if not valid_indices:
    #     raise ValueError("No matching indices found between AnnData and feature data.")
    # matching_labels = data.loc[valid_indices, 'label']
    # image_type_df = pd.DataFrame({
    #     'image_type': matching_labels.values,
    #     'cell_index': valid_indices
    # })
    # sp_data.uns['image_type'] = image_type_df
    # return sp_data

# def plot_cluster(sp_adata, output_path):
#     image_type_df = sp_adata.uns['image_type']
#     cell_locations_df = sp_adata.uns['cell_locations']

#     merged_df = pd.merge(cell_locations_df, image_type_df, on='cell_index')

#     merged_df['image_type'] = merged_df['image_type'].astype(int)

#     num_clusters = len([i for i in merged_df['image_type'].unique() if i >=0])
#     colors = plt.cm.get_cmap('tab10', num_clusters)

#     plt.figure(figsize=(10, 8))

#     for cluster_id in range(num_clusters):
#         cluster_data = merged_df[merged_df['image_type'] == cluster_id]
#         plt.scatter(
#             cluster_data['x'], 
#             -cluster_data['y'], 
#             label=f'Cluster {cluster_id}', 
#             color=colors(cluster_id), 
#             s=10, alpha=0.8
#         )

#     # 添加图例和标题
#     plt.legend(title="Cluster", loc='upper right')
#     plt.title("Cluster Visualization")
#     plt.xlabel("X Coordinate")
#     plt.ylabel("Y Coordinate")
#     plt.axis("equal")  # 保持坐标比例一致
#     plt.savefig(os.path.join(output_path, 'Clustering.pdf'))