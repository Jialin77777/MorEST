import os

data_name = 'Col_V1'#'Breast_S1_R2_100pctUMI' Ova_Xe1_100pctUMI
output_name = 'test999999'
Clust_number =1 # 1 或 2 代表聚类及后续个数, 需要修改 n_clusters nu n_neighbo 参数
is_show = False # False 表示不 保存中间结果, 且不输出任何信息

##############################################
## cell_feature_extractor参数
pixel_size_raw = None #0.3035714286#0.265625#None#0.2833#0.2125
cell_id_column = 'cell_index'
no_shift = False
random_weights = False
device_cell = 'cuda'
smoothen_method = 'cv'
reduction_method = None
n_components = None


## AE参数
device_AE = "cuda" 
epoch_num = 100
batch_size = 32
latent_dim = 50
learning_rate = 1e-4


## 聚类参数
clustering_method = 'kmeans' ## 可选 kmeans
n_clusters = 10 # 6 或 [6, 7]


## CTI参数
cell_class_column = 'cell_type'
InitProp = None
nu = 15 # 10 或 [30, 70]
n_neighbo = 100 # 200 或 [200, 200]
hs_ST = False
UMI_min_sigma = 20


## gene_dec参数
sc_celltype = 'cell_type'
sp_celltype = 'discrete_label_ct'
spot_index = "spot_index"
n_epochs = 1000
lr = 1e-1
eta = 0
patience = 100
print_every = 50
device = "cuda"    # 自动选择 cuda 或 cpu


## inter参数
ct_neigh = 100
ct_iter = 50
ct_threshold = 0.001
k_fallback = 100
gene_neigh = 50
gene_iter = 5
if Clust_number == 1:
    type_cols = ("image_type",)
    type_num = 1
else:
    type_cols = ("image_type1", "image_type2")
    type_num = 2

##############################################
## 
total_path = '/home/guest/sunjl/Spatialscope/data'
output_dir = '/home/guest/sunjl/Spatialscope/output'
data_dir = os.path.join(total_path, data_name)
sp_data_path = os.path.join(data_dir,'sp_adata.h5ad')
sp_data_ns_path = os.path.join(data_dir,'sp_adata_ns.h5ad')
sc_adata_path = os.path.join(data_dir,'sc_adata.h5ad')
image_fp = os.path.join(data_dir,'pic.tif')

cfe_output_dir = os.path.join(output_dir, data_name, output_name, "cfe")
AE_output_dir = os.path.join(output_dir, data_name, output_name, "AE")
cluster_output_dir = os.path.join(output_dir, data_name, output_name, "cluster")
CTI_output_dir = os.path.join(output_dir, data_name, output_name)
gene_dec_output_path = os.path.join(output_dir, data_name, output_name, "dec_decon")
inter_output_path = os.path.join(output_dir, data_name, output_name, f"MorEST")

params_path = {
    "data_name": data_name,
    "data_dir": data_dir,
    "sp_data_path": sp_data_path,
    "sp_data_ns_path": sp_data_ns_path,
    "sc_adata_path": sc_adata_path,
    "image_fp": image_fp,
    "output_dir": output_dir,
    "total_path": total_path,
    "output_name": output_name,
    'Clust_number' : Clust_number,
}

params_cfe = {
    "pixel_size_raw": pixel_size_raw,
    "cell_id_column": cell_id_column,
    "no_shift": no_shift,
    "random_weights": random_weights,
    "device": device_cell,
    "smoothen_method": smoothen_method,
    "reduction_method": reduction_method,
    "n_components": n_components,
    "output_dir": cfe_output_dir,
    "he_name": data_name,
}

params_AE = {
    "epoch_num": epoch_num,
    "batch_size": batch_size,
    "latent_dim": latent_dim,
    "learning_rate": learning_rate,
    "device": device_AE,
    "output_dir": AE_output_dir,
    "output_name": output_name,
}

params_cluster = {
    "n_clusters": n_clusters,
    "clustering_method": clustering_method,
    "output_dir": cluster_output_dir,
}

params_CTI = {
    "nu": nu,
    "n_neighbo": n_neighbo,
    "UMI_min_sigma": UMI_min_sigma,
    "hs_ST": hs_ST,
    "cell_class_column": cell_class_column,
    "InitProp": InitProp,
    "output_dir": CTI_output_dir,
}

params_dec = {
    "sc_celltype": sc_celltype,
    "sp_celltype": sp_celltype,
    "spot_index": spot_index,
    "output_path": gene_dec_output_path,
    "n_epochs": n_epochs,
    "lr": lr,
    "eta": eta,
    "patience": patience,
    "print_every": print_every,
    "device": device,
}

params_int = {
    "output_path": inter_output_path,
    "ct_neigh": ct_neigh,
    "ct_iter": ct_iter,
    "ct_threshold": ct_threshold,
    "k_fallback": k_fallback,
    "gene_neigh": gene_neigh,
    "gene_iter": gene_iter,
    "type_cols": type_cols,
    "type_num": type_num,
}