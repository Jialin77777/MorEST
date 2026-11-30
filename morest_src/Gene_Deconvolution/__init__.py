import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.preprocessing import OneHotEncoder
import torch
import torch.nn.functional as F
from scipy import sparse
import scipy.sparse as sp
import os

from .unit_dec import *
from .model import *
    

def run_deconvolution(
    sc_data,
    sp_data,
    sc_celltype="cell_type",
    sp_celltype="discrete_label_ct",
    spot_index="spot_index_ori",
    output_path="deconvolution",
    n_epochs=200,
    lr=1e-2,
    eta=0.01,
    patience=20,
    print_every=50,      
    device=None
):

    """
    What this function does:
        Run the full deconvolution pipeline: map the single-cell reference expression (scRNA-seq)
        to the spatial transcriptomics (ST) data, estimate the cell-to-spot mapping, reconstruct the
        expression matrix aligned to spots (or cell locations), and finally return an AnnData object
        for the deconvolution result (optionally saved to disk).

    Args:
        sc_data: AnnData, single-cell reference data (scRNA-seq)
        sp_data: AnnData, spatial transcriptomics data (ST)
        sc_celltype: str, default "cell_type"
            Column name in `ad_sc.obs` storing cell-type labels
        sp_celltype: str, default "discrete_label_ct"
            Column name in `ad_sp.obs` storing spot-level type/cluster labels (used to constrain mapping)
        spot_index: str, default "spot_index_ori"
            Column name used to identify spots (for spot alignment and filtering)
        output_path: str or None, default "deconvolution"
            Output directory. If not None, the deconvolution result will be saved as `dec.h5ad` under this folder.
        n_epochs: int, default 200
            Number of training epochs for the mapping model
        lr: float, default 1e-2
            Learning rate
        eta: float, default 0.01
            Coefficient for a regularization/constraint term (exact meaning depends on `train_mapping`)
        patience: int, default 20
            Early-stopping patience (if supported by the training implementation)
        print_every: int, default 50
            Print training status (e.g., loss / cosine similarity) every N epochs (depends on `train_mapping`)
        device: str or None
            Training device ("cuda" or "cpu"). If None, automatically selects "cuda" when available, otherwise "cpu".

    Returns:
        adata_deconv: AnnData
            The deconvolution output (with a sparse expression matrix), and written to `dec.h5ad` when
            `output_path` is not None.
            - X: reconstructed/deconvolved expression matrix (spot/cell-location × genes)
            - obs: metadata copied from `ad_sp.uns["cell_locations"]`
            - var: gene metadata aligned to `shared_genes`
    """    
    
    
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 1: Load and preprocess
    ad_sc = load_and_preprocess_sc(sc_data)
    ad_sp = load_and_preprocess_sp(sp_data)
    
    
    
    
    
    # 2. 找出整行全零的 spot
    X = ad_sp.X
    if sp.issparse(X):
        row_sum = X.sum(axis=1).A1  # 稀疏矩阵转成一维 array
    else:
        row_sum = np.asarray(X.sum(axis=1)).ravel()

    zero_mask = (row_sum == 0)
    zero_spots = ad_sp.obs_names[zero_mask]

    print(f"Before deletion: {ad_sp.n_obs} spots, including {zero_mask.sum()} all zeros")

    # 3. 删除全零 spot
    ad_sp = ad_sp[~zero_mask].copy()
    print(f"After deletion: {ad_sp.n_obs} spots")
    
    for key in ['cell_locations', 'cell_locations_all', 'image_type']:
        if key in ad_sp.uns:
            df = ad_sp.uns[key]
            if 'spot_index' in df.columns:
                before = len(df)
                df = df[~df['spot_index'].isin(zero_spots)].copy()
                ad_sp.uns[key] = df
                after = len(df)
                print(f"{key}: Before deletion {before} row，After deletion {after} row")
        
    
    
    
    
    

    ad_sc, ad_sp, shared_genes = match_shared_genes(ad_sc, ad_sp)
    ad_sp, cell_locs = filter_shared_spots(ad_sp, spot_index_col=spot_index)

    sc_celltypes, sp_celltypes = extract_cell_types(ad_sc, cell_locs, sc_celltype, sp_celltype)
    ad_sc, ad_sp = apply_batch_correction(ad_sc, ad_sp, gamma_key="estimated_be")

    # Step 2: Prepare matrices
    S = ad_sc.X
    print(ad_sc.X.max())
    G = ad_sp.X
    print(ad_sp.X.max())
    M_mask = generate_M_mask(ad_sc, cell_locs, sc_celltype, sp_celltype)
    
    T_sp, spot_order, T_sp_df = build_T_sp(cell_locs)

    S_list, T_sp_list, celltype_indices = group_by_cell_type(S, T_sp, sc_celltypes, sp_celltypes)

    # Step 3: Model training
    S_list_torch = [torch.tensor(s, dtype=torch.float32, device=device) for s in S_list]
    G_torch = torch.tensor(G, dtype=torch.float32, device=device)
    T_sp_list = [torch.tensor(T_sp_i, dtype=torch.float32, device=device) for T_sp_i in T_sp_list]
    M_mask_torch = torch.tensor(M_mask, dtype=torch.bool, device=device)

    M_logits_list = initialize_m_logits(S_list_torch, T_sp_list, device=device)

    M_logits_trained = train_mapping(
        M_logits_list, S_list_torch, G_torch, T_sp_list,
        n_epochs=n_epochs, lr=lr, eta=eta, patience=patience,
        device=device, print_every=print_every 
    )
    
    M = combine_m_logits(M_logits_trained, M_mask_torch, celltype_indices)
    S = torch.tensor(S, dtype=torch.float32, device=device)
    data = M@S
    data_cpu = to_numpy(data)


    shared_genes = shared_genes.sort_values()
    #print(T_sp_df)
    
    X = pd.DataFrame(
    data = data_cpu,
    index = T_sp_df.index,         # 行名来自 M（如 spot ID）
    columns = shared_genes.sort_values()     # 列名来自 S（基因名）
    )

    print(X.values.max())
        
    X_sparse = sparse.csr_matrix(X)
    obs = ad_sp.uns["cell_locations"].copy()
    var = ad_sp.var.loc[shared_genes].copy()

    adata_deconv = AnnData(X=X_sparse, obs=obs, var=var)
    if output_path is not None:
        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
    adata_deconv.write(os.path.join(output_path, "dec.h5ad"))
    print(f"Deconvolution result saved to: {output_path}")
    return adata_deconv