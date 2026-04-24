from .cluster_model import *
from .unit_clu import *
import os

def cluster(data, sp_data, is_show=True,  output_dir=None, n_clusters = 8,
            clustering_method = 'agglomerative', spot_index="spot_index"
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
    
    result = perform_clustering(data, sp_data, clustering_method, n_clusters)
    result_df = load_and_preprocess_sp(result, spot_index)
    
    if output_dir is not None and is_show:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "sp_adata_ns_c.h5ad")
        result_df.write(output_path)
        plot_cluster(result_df, output_dir)
        plot_cluster_all(result_df, output_dir)
    
    
    
    print("Clustering is completed")

    return result_df