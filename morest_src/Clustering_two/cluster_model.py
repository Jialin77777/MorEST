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


    return labels

def plot_cluster(sp_adata, output_path):
    image_type_df = sp_adata.uns['image_type']
    cell_locations_df = sp_adata.uns['cell_locations']

    merged_df = pd.merge(cell_locations_df, image_type_df, on='cell_index')

    merged_df['image_type'] = merged_df['image_type'].astype(int)

    num_clusters = len([i for i in merged_df['image_type'].unique() if i >=0])
    colors = plt.cm.get_cmap('tab10', num_clusters)

    plt.figure(figsize=(10, 8))

    for cluster_id in range(num_clusters):
        cluster_data = merged_df[merged_df['image_type'] == cluster_id]
        plt.scatter(
            cluster_data['x'], 
            -cluster_data['y'], 
            label=f'Cluster {cluster_id}', 
            color=colors(cluster_id), 
            s=10, alpha=0.8
        )

    # 添加图例和标题
    plt.legend(title="Cluster", loc='upper right')
    plt.title("Cluster Visualization")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.axis("equal")  # 保持坐标比例一致
    plt.show()
    plt.savefig(os.path.join(output_path, 'Clustering.pdf'))