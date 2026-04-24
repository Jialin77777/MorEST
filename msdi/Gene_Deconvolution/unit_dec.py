import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.preprocessing import OneHotEncoder
import torch
import torch.nn.functional as F
from scipy import sparse

def load_and_preprocess_sc(sc_data):
    """
    Load and preprocess single-cell data (sc):
    - Convert sparse matrix to dense
    - Filter marker genes
    - Apply log1p transformation if needed
    """
    ad_sc = sc_data
    ad_sc.obs_names_make_unique()

    if isinstance(ad_sc.X, sparse.csr_matrix):
        ad_sc.X = ad_sc.X.toarray()

    if 'Marker' in ad_sc.var.columns:
        ad_sc = ad_sc[:, ad_sc.var['Marker']]
        
    if ad_sc.X.max() < 30:
        ad_sc.X = np.exp(ad_sc.X) - 1

    return ad_sc


def load_and_preprocess_sp(sp_data):
    """
    Load & preprocess spatial AnnData:
    - Densify X if sparse; safe max check
    - expm1 invert if values look logged (max < 30)
    - Save original obs_names in obs['spot_index_ori']
    - Rename obs_names -> spot_0, spot_1, ...
    - Write obs['spot_index'] to match new names
    - Rewrite uns['cell_locations'] / uns['cell_locations_all'] with the same mapping
    - Update uns['image_type'].cell_index using old->new mapping (if present)
    """

    # 1) Read
    ad_sp = sp_data
    ad_sp.obs_names_make_unique()

    # 2) Densify + safe max + expm1 inverse if needed
    if isinstance(ad_sp.X, sparse.csr_matrix):
        ad_sp.X = ad_sp.X.toarray()
        
    if ad_sp.X.max() < 30:
        ad_sp.X = np.exp(ad_sp.X) - 1

    return ad_sp   
        
        
    

def match_shared_genes(ad_sc, ad_sp):
    """
    Match shared genes between sc and sp datasets,
    and sort them alphabetically.
    Return filtered AnnData objects and the shared gene list.
    """
    shared_genes = ad_sp.var_names.intersection(ad_sc.var_names)
    shared_genes = shared_genes.sort_values()

    ad_sc = ad_sc[:, shared_genes].copy()
    ad_sp = ad_sp[:, shared_genes].copy()
    
    assert all(ad_sp.var_names == ad_sc.var_names), "基因顺序不一致"

    return ad_sc, ad_sp, shared_genes


def filter_shared_spots(ad_sp, spot_index_col="spot_index"):
    """
    Filter spatial data to retain only spots that are shared
    between ad_sp.obs_names and ad_sp.uns["cell_locations"][spot_index_col].

    Parameters:
        ad_sp: AnnData object with spatial data
        spot_index_col: Column name in ad_sp.uns["cell_locations"]

    Returns:
        Tuple: (filtered ad_sp, filtered cell_locs)
    """
    if "cell_locations" not in ad_sp.uns:
        raise ValueError("Missing 'cell_locations' in ad_sp.uns")

    cell_locs = ad_sp.uns["cell_locations"].copy()

    if spot_index_col not in cell_locs.columns:
        raise ValueError(f"'{spot_index_col}' column not found in cell_locations")

    shared_spots = ad_sp.obs_names.intersection(cell_locs[spot_index_col].unique())
    ad_sp = ad_sp[shared_spots].copy()
    cell_locs = cell_locs[cell_locs[spot_index_col].isin(shared_spots)].copy()

    return ad_sp, cell_locs


def extract_cell_types(ad_sc, cell_locs, sc_celltype_col, sp_celltype_col):
    """
    Extract cell type labels from sc and sp data.

    Parameters:
        ad_sc: AnnData object for single-cell data
        cell_locs: DataFrame from ad_sp.uns["cell_locations"]
        sc_celltype_col: column name in ad_sc.obs (e.g., 'cell_type')
        sp_celltype_col: column name in cell_locs (e.g., 'discrete_label_ct')

    Returns:
        sc_celltypes: np.array of cell type labels in sc data
        sp_celltypes: np.array of cell type labels in spatial cell_locs
    """
    sc_celltypes = ad_sc.obs[sc_celltype_col].astype(str).values
    sp_celltypes = cell_locs[sp_celltype_col].astype(str).values
    
    shared_celltypes = np.intersect1d(np.unique(sc_celltypes), np.unique(sp_celltypes))
    ad_sc = ad_sc[pd.Series(sc_celltypes).isin(shared_celltypes).values].copy()
    cell_locs = cell_locs[pd.Series(sp_celltypes).isin(shared_celltypes).values].copy()

    return sc_celltypes, sp_celltypes


def apply_batch_correction(ad_sc, ad_sp, gamma_key='estimated_be'):
    """
    Apply batch correction to sc data based on estimated_be from sp data.
    
    Parameters:
        ad_sc: single-cell AnnData (will be modified in-place)
        ad_sp: spatial AnnData (must contain estimated_be in .var)
        gamma_key: column in ad_sp.var containing correction values

    Returns:
        ad_sc: corrected single-cell AnnData
    """
    if gamma_key not in ad_sp.var.columns:
        raise ValueError(f"'{gamma_key}' not found in ad_sp.var")

    gamma = np.array(ad_sp.var[gamma_key]).squeeze()
    
    # 5. 处理无效值：NaN、0、inf 全部改为 1（不影响结果）
    gamma[np.isnan(gamma)] = 1
    gamma[gamma == 0] = 1
    gamma[np.isinf(gamma)] = 1

    if hasattr(ad_sc.X, "toarray"):
        ad_sc.X = ad_sc.X.toarray()
        
    ref_sum = (ad_sc.X).sum(axis=1).mean()
    print("[ref] ref_sum =", float(ref_sum), " finite=", np.isfinite(ref_sum))
    if hasattr(ad_sp.X, "toarray"):
        ad_sp.X = ad_sp.X.toarray()
        
    ad_sp.X = ad_sp.X / ad_sp.X.sum(axis=1)[:, None] * ref_sum 

    ad_sc.X = ad_sc.X * gamma[None, :]
    

    return ad_sc, ad_sp


from sklearn.preprocessing import OneHotEncoder

def build_T_sp(cell_locs, spot_index_col="spot_index"):
    """
    Build one-hot encoded T_sp matrix (cell-to-spot mapping).
    
    Parameters:
        cell_locs: DataFrame from ad_sp.uns["cell_locations"]
        spot_index_col: column name in cell_locs with spot identifiers

    Returns:
        T_sp: np.ndarray of shape (n_cells, n_spots)
        spot_order: list of spot indices (int) corresponding to T_sp columns
    """
    if spot_index_col not in cell_locs.columns:
        raise ValueError(f"'{spot_index_col}' not found in cell_locs")

    # Clean "spot_" prefix if needed
    cell_locs["spot_index_clean"] = cell_locs[spot_index_col].astype(str).str.replace("spot_", "", regex=False)
    

    # Convert to integer index and reshape
    spot_index_arr = cell_locs["spot_index_clean"].astype(int).values.reshape(-1, 1)
    
    cell_names = cell_locs['cell_index'].astype(str).values 

    # One-hot encode
    #encoder = OneHotEncoder(sparse_output=False)
    try:
        encoder = OneHotEncoder(sparse=False)
    except:
        encoder = OneHotEncoder(sparse_output=False)
    T_sp = encoder.fit_transform(spot_index_arr)

    # Get spot index order (as int)
    spot_order = encoder.categories_[0].astype(int).tolist()
    T_sp_df = pd.DataFrame(T_sp, index=cell_names, columns=spot_order)

    return T_sp, spot_order, T_sp_df


import numpy as np

def generate_M_mask(ad_sc, cell_locs, sc_celltype_col, sp_celltype_col):
    """
    Generate the M_mask mapping matrix based on cell types from sc and sp datasets.

    Parameters:
        ad_sc : AnnData
            Single-cell AnnData object, with cell types stored in ad_sc.obs.
        cell_locs : pd.DataFrame
            Spatial cell location data, with cell types in the specified column.
        sc_celltype_col : str
            Column name in ad_sc.obs indicating single-cell types.
        sp_celltype_col : str
            Column name in cell_locs indicating spatial cell types.

    Returns:
        M_mask : np.ndarray (bool)
            A boolean mask matrix (n_sp_cells × n_sc_cells) indicating type matches.
    """

    sc_celltypes = ad_sc.obs[sc_celltype_col].astype(str).values
    sp_celltypes = cell_locs[sp_celltype_col].astype(str).values

    M_mask = (sp_celltypes[:, None] == sc_celltypes[None, :])  # boolean match matrix

    # Debug check: whether there are spatial cells with no matching single cells
    unmapped_count = np.sum(M_mask.sum(axis=1) == 0)
    if unmapped_count > 0:
        print(f"⚠️ {unmapped_count} spatial cells could not be mapped! Some rows in M_mask are all zeros.")

    return M_mask


def group_by_cell_type(S, T_sp, sc_celltypes, sp_celltypes):
    """
    Group S and T_sp by shared cell types.

    Parameters:
        S: np.ndarray (n_sc_cells, n_genes)
        T_sp: np.ndarray (n_sp_cells, n_spots)
        sc_celltypes: array of cell type labels for sc cells
        sp_celltypes: array of cell type labels for sp cells

    Returns:
        S_list: list of (n_sc_i, n_genes) arrays
        T_sp_list: list of (n_sp_i, n_spots) arrays
        M_mask: (n_sp_cells, n_sc_cells) boolean matrix
        celltype_indices: list of tuples (idx_sp, idx_sc)
    """

    S_list, T_sp_list = [], []
    celltype_indices = {}
    
    unique_celltypes = np.sort(np.unique(sc_celltypes))
    
    for i, celltype in enumerate(unique_celltypes):
        sc_mask = (sc_celltypes == celltype)
        sc_indices = np.where(sc_mask)[0]  
        S_list.append(S[sc_mask, :])
        
        # 空间细胞的索引
        sp_mask = (sp_celltypes == celltype)
        sp_indices = np.where(sp_mask)[0]  
        T_sp_list.append(T_sp[sp_mask, :])
        
        # 保存索引信息
        celltype_indices[i] = {
            'sc_indices': sc_indices, 
            'sp_indices': sp_indices   
        }

    return S_list, T_sp_list, celltype_indices


def to_numpy(tensor):
    """
    Convert torch tensor (with .detach()) to numpy.
    Handles both torch.Tensor and np.ndarray input.
    """
    return tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor