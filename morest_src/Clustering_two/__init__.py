from .cluster_model import perform_clustering, plot_cluster
import pandas as pd
from .unit_clu import *
import os

def cluster(data, sp_data, is_show=True, output_dir=None, n_clusters = [5, 10],
            clustering_method = 'agglomerative',
            ):
    
    """
    What this function does:
        Perform clustering on the input features and write the cluster labels back to the spatial AnnData.
        If `output_dir` is provided, save the updated h5ad file and generate cluster visualization plots.

    Args:
        data: array-like / DataFrame / AnnData (implementation-dependent),
              the input features used for clustering (e.g., image features, reduced features, etc.)
        sp_data: AnnData, the spatial transcriptomics AnnData object to which clustering labels will be written
        is_show: bool, whether to display progress and save outputs (effective when `output_dir` is provided)
        output_dir: str, the output directory path (used to save the h5ad file and plots)
        n_clusters: int, the number of clusters
        clustering_method: str, the clustering method (e.g., 'agglomerative')
        spot_index: str, the spot index column name (used for preprocessing and alignment of spatial data)

    Returns:
        result_df: AnnData, the spatial AnnData with cluster labels added (and optionally saved to disk)
    """
    
    data['image_type1'] = perform_clustering(data, sp_data, clustering_method, n_clusters[0])
    
    data['image_type2'] = perform_clustering(data, sp_data, clustering_method, n_clusters[1])
    
    df_loc = sp_data.uns['cell_locations'].copy()
    ef = data[['image_type1', 'image_type2']].copy()

    df_loc['cell_index'] = df_loc['cell_index'].astype(str)
    ef.index = ef.index.astype(str) 
    merged = df_loc.merge(
        ef, left_on='cell_index', right_index=True, how='left', validate='many_to_one'
    )
    sp_data.uns['cell_locations'] = merged
    result_df = load_and_preprocess_sp(sp_data, spot_index="spot_index")
    
    
    # data['label1'] = perform_clustering(data, sp_data, clustering_method, n_clusters[0])
    # data['label2'] = perform_clustering(data, sp_data, clustering_method, n_clusters[1])
    
    # image_features_index = sp_data.uns['cell_locations'].cell_index
    # valid_indices = [idx for idx in image_features_index if idx in data.index]
    # if not valid_indices:
    #     raise ValueError("No matching indices found between AnnData and feature data.")

    # matching_labels1 = data.loc[valid_indices, 'label1']
    # matching_labels2 = data.loc[valid_indices, 'label2']
    # image_type_df = pd.DataFrame({
    #     'image_type1': matching_labels1.values,
    #     'image_type2': matching_labels2.values,
    #     'cell_index': valid_indices
    # })
    # sp_data.uns['image_type'] = image_type_df

    if output_dir is not None and is_show:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "sp_adata_ns_c.h5ad")
        result_df.write(output_path)
        # plot_cluster(sp_data, output_dir)
    print("Clustering is completed")

    return sp_data