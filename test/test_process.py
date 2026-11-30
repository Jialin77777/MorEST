from morest.Cell_Feature_Extractor import extract_cell_features
from morest.Dimension_Reduction import dimensionality_reduction, merge_features
from morest.Clustering import cluster as cluster_1
from morest.Clustering_two import cluster as cluster_2
from morest.Cell_Type_Identification import run_spatial_scope_new as run_spatial_scope_new_1
from morest.Cell_Type_Identification_two import run_spatial_scope_new as run_spatial_scope_new_2
from morest.Gene_Deconvolution import run_deconvolution
from morest.Interpolation import run_Interpolation
import logging
from morest.utils import PrintController, save_params, general_params
import scanpy as sc
import os
from config import is_show, params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int


@PrintController
def main_all(params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int, is_show = True):
    data_name = params_path["data_name"]
    sp_data_ns_path = params_path["sp_data_ns_path"]
    sc_adata_path = params_path["sc_adata_path"]
    image_fp = params_path["image_fp"]
    output_dir = params_path["output_dir"]
    output_name = params_path["output_name"]
    Clust_number = params_path["Clust_number"]
    
    output_dir = os.path.join(output_dir, data_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.join(output_dir, output_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    sp_data_ns = sc.read_h5ad(sp_data_ns_path)
    sc_adata = sc.read_h5ad(sc_adata_path)
    
    if is_show:
        cls_df, sub_df, rgb_df = extract_cell_features(image_fp, sp_data_ns, **params_cfe)
        save_params(params_cfe['output_dir'], params_cfe)
        print("---------------------------------------")

        cls_df = cls_df.set_index(cls_df.columns[0]) 
        sub_df = sub_df.set_index(sub_df.columns[0]) 
        rgb_df = rgb_df.set_index(rgb_df.columns[0]) 
        concatenated_df = merge_features(None, None, cls_df, sub_df, rgb_df)
        emb_features = dimensionality_reduction(concatenated_df, **params_AE)
        save_params(params_AE['output_dir'], params_AE)
        print("---------------------------------------")
        if Clust_number == 1:
            sp_adata_ns_c = cluster_1(emb_features, sp_data_ns, **params_cluster)
        else:
            sp_adata_ns_c = cluster_2(emb_features, sp_data_ns, **params_cluster)
        save_params(params_cluster['output_dir'], params_cluster)
        print("---------------------------------------")

        if Clust_number == 1:
            sp_adata_be = run_spatial_scope_new_1(sp_adata_ns_c, sc_adata, **params_CTI)
            save_params(os.path.join(params_CTI['output_dir'],f"nu{params_CTI['nu']}_n_neighbo{params_CTI['n_neighbo']}"), params_CTI)
        else:
            sp_adata_be = run_spatial_scope_new_2(sp_adata_ns_c, sc_adata, **params_CTI)
            save_params(os.path.join(params_CTI['output_dir'],f"nu{params_CTI['nu'][0]}_n_neighbo{params_CTI['n_neighbo'][0]}_nu{params_CTI['nu'][1]}_n_neighbo{params_CTI['n_neighbo'][1]}"), params_CTI)
        print("---------------------------------------")
        
        adata = run_deconvolution(sc_adata, sp_adata_be,**params_dec)
        save_params(params_dec['output_path'], params_dec)
        print("---------------------------------------")
            
        run_Interpolation(adata, sp_data_ns, **params_int)
        save_params(params_int['output_path'], params_int)
        print("All is completed")
    else:
        cls_df, sub_df, rgb_df = extract_cell_features(image_fp, sp_data_ns, is_show,**params_cfe)
        cls_df = cls_df.set_index(cls_df.columns[0]) 
        sub_df = sub_df.set_index(sub_df.columns[0]) 
        rgb_df = rgb_df.set_index(rgb_df.columns[0]) 
        concatenated_df = merge_features(None, None, cls_df, sub_df, rgb_df)
        emb_features = dimensionality_reduction(concatenated_df, is_show, **params_AE)
        if Clust_number == 1:
            sp_adata_ns_c = cluster_1(emb_features, sp_data_ns, is_show, **params_cluster)
            sp_adata_be = run_spatial_scope_new_1(sp_adata_ns_c, sc_adata, is_show, **params_CTI)
        else:
            sp_adata_ns_c = cluster_2(emb_features, sp_data_ns, is_show, **params_cluster)
            sp_adata_be = run_spatial_scope_new_2(sp_adata_ns_c, sc_adata, is_show, **params_CTI)
        adata = run_deconvolution(sc_adata, sp_adata_be,**params_dec)
        run_Interpolation(adata, sp_data_ns, **params_int)

if __name__ == "__main__":
    if not is_show:
        main_all.disable_print()
    main_all(params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int, is_show)
    
    
    
    # # name_list = [
    #     # "B1_in_500",
    #     # "B1_in_1000",
    #     # "B1_in_2500",
    #     # "B1_in_5000",
    #     # "B1_in_7500",
    #     # "B2_in_500",
    #     # "B2_in_1000",
    #     # "B2_in_2500",
    #     # "B2_in_5000",
    #     # "B2_in_7500",
    #     # "Breast_S1_R1_100pctUMI",
    #     # "Breast_S1_R1_100R8",
    #     # "Breast_S1_R1_100R25",
    #     # "Breast_S1_R1_100R75",
    #     # "Breast_S1_R1_100R100",
    #     # "Breast_S1_R2_100pctUMI",
    #     # "Breast_S1_R2_100R8",
    #     # "Breast_S1_R2_100R25",
    #     # "Breast_S1_R2_100R75",
    #     # "Breast_S1_R2_100R100",
    # # ]
    # name_list = [
    #     # "Ova_in_500",
    #     # "Ova_in_1000",
    #     # "Ova_in_2500",
    #     # "Ova_in_5000",
    #     # "Ova_in_7500",
    #     "Ova_Xe1_100pctUMI",
    #     # "Ova_Xe1_100R8",
    #     # "Ova_Xe1_100R25",
    #     # "Ova_Xe1_100R75",
    #     # "Ova_Xe1_100R100",
    # ]
    # for data_name in name_list:
    #     print(f'{data_name}正在运行')
    #     params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int = general_params(data_name, params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int)
    #     if not is_show:
    #         main_all.disable_print()
    #     main_all(params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int, is_show)
    #     main_all.enable_print()
        