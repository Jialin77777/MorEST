import scanpy as sc
import numpy as np
import pandas as pd
import anndata as ad
import random
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.spatial import distance_matrix
from scipy.sparse import issparse
from typing import Optional, Tuple, Dict, List
import os
import torch
from .model import *
from .unit_clu import *

def run_Interpolation(
    adata_data,
    sp_adata_data,
    output_path="singlecell",
    ct_neigh=20,
    ct_iter=50,
    ct_threshold=0.001,
    k_fallback=100,
    gene_neigh=50,
    gene_iter=50,
    type_cols=("image_type1", "image_type2"),
    type_num=2,
):
    
    """
    What this function does:
        Reconstruct a single-cell–resolution expression matrix on the “real cell coordinates / nucleus segmentation”
        table, and interpolate/smooth missing cell-type labels and gene expression:
        1) Build a new AnnData (`real_adata`) from `sp_adata.uns['cell_locations_real']`, where observations are the
           real cells listed in that table;
        2) Match `adata` (with expression and `discrete_label_ct`) to `real_adata` by `segmentation_label`, and copy
           expression vectors and cell-type annotations for the matched cells;
        3) For cells with missing/unmatched cell-type labels, perform spatial neighborhood–based label propagation
           under image-type constraints (cell-type interpolation), followed by a KNN fallback fill for remaining NAs;
        4) After cell types are fixed/filled, smooth (interpolate) gene expression for cells marked as “update”
           via graph/Laplacian smoothing (gene interpolation);
        5) Align the smoothed single-cell results back to the spatial metadata (e.g., `spot_index`, `cell_index`)
           using `sp_adata.uns['cell_locations']`, and save the final single-cell AnnData to disk.

    Args:
        adata_data: AnnData
            Input single-cell–level AnnData (with expression). `adata.obs` must contain:
            - 'segmentation_label': used to match against the real-cell table
            - 'discrete_label_ct': cell-type annotation (may contain missing values)
            - 'x', 'y': cell coordinates (used for neighborhood propagation)
        sp_adata_data: AnnData
            Spatial AnnData. `sp_adata.uns` must contain:
            - 'cell_locations_real': real-cell/nucleus table (must include `cell_index` and `segmentation_label`)
            - 'cell_locations': mapping table to link cells back to spots
              (includes `segmentation_label`, `spot_index`, `cell_index`, etc.)
        output_path: str or None, default "singlecell"
            Output directory. If not None, the result will be saved as `singlecell.h5ad` under this folder.
        ct_neigh: int, default 20
            Number of neighbors (k in KNN) used for cell-type label propagation.
        ct_iter: int, default 50
            Maximum number of iterations for cell-type label propagation.
        ct_threshold: float, default 0.001
            Stopping threshold for label propagation (e.g., stop when the fraction of changed labels falls below
            this value; the exact behavior depends on the propagation implementation).
        k_fallback: int, default 100
            KNN fallback fill after propagation: maximum neighbors to consider when filling remaining NAs.
        gene_neigh: int, default 50
            Number of neighbors used for gene-expression smoothing/interpolation.
        gene_iter: int, default 50
            Number of iterations for gene-expression smoothing/interpolation.
        type_cols: tuple[str, ...], default ("image_type1", "image_type2")
            Columns used as “type” constraints when searching neighbors (e.g., image-feature–derived cluster labels).
        type_num: int, default 2
            How many columns from `type_cols` are jointly used as the type constraint:
            - 1: only require the first column to match
            - 2: require the first two columns to match (e.g., both image_type1 & image_type2)

    Returns:
        None
            This function primarily outputs results by writing `output_path/singlecell.h5ad`
            (the interpolated/smoothed single-cell AnnData).
    """
    
    
    adata = adata_data
    sp_adata = sp_adata_data
    
    # --- Checks ---
    key_real = "cell_locations_real"
    if key_real not in sp_adata.uns:
        raise KeyError(f"Missing sp_adata.uns['{key_real}'].")

    df_real = sp_adata.uns[key_real]
    if not isinstance(df_real, pd.DataFrame):
        raise TypeError(f"sp_adata.uns['{key_real}'] must be a pandas.DataFrame.")

    required_cols = {"cell_index", "segmentation_label"}
    missing = required_cols - set(df_real.columns)
    if missing:
        raise KeyError(f"cell_locations_real missing columns: {missing}")

    if "segmentation_label" not in adata.obs.columns:
        raise KeyError("adata.obs must contain 'segmentation_label'.")
    if "discrete_label_ct" not in adata.obs.columns:
        raise KeyError("adata.obs must contain 'discrete_label_ct'.")
    
    
    # --- Build new AnnData using genes from `adata` only ---
    genes = adata.var_names
    n_obs = len(df_real)
    n_vars = len(genes)

    # Zero-sparse matrix
    X_zero = sparse.csr_matrix((n_obs, n_vars), dtype=np.float32)

    # obs from cell_locations_real
    obs = df_real.copy()
    obs.index = obs["cell_index"].astype(str)
    # drop duplicated obs_names if any
    obs = obs[~obs.index.duplicated(keep="first")].copy()
    obs.index.name = None

    # var from adata
    var = adata.var.loc[genes].copy()

    real_adata = sc.AnnData(X=X_zero, obs=obs, var=var)
    
    
    # --- Match by segmentation_label and transfer expression + discrete_label_ct ---
    real_lbl = real_adata.obs["segmentation_label"].astype(str)
    adata_lbl = adata.obs["segmentation_label"].astype(str)

    # keep first occurrence if duplicated in adata
    adata_first_mask = ~adata_lbl.duplicated(keep="first")
    adata_label_to_row = dict(zip(adata_lbl[adata_first_mask].values,
                                np.where(adata_first_mask)[0]))
    real_label_to_row = dict(zip(real_lbl.values, np.arange(real_adata.n_obs)))

    overlap_labels = set(real_label_to_row.keys()) & set(adata_label_to_row.keys())
    print(f"overlap labels: {len(overlap_labels)}")

    # prepare obs column for discrete_label_ct
    real_adata.obs["discrete_label_ct"] = pd.Series(index=real_adata.obs_names, dtype=object)

    # ensure efficient row assignments
    X_target = real_adata.X.tolil()

    for lbl in overlap_labels:
        r = real_label_to_row[lbl]
        a = adata_label_to_row[lbl]

        # full-vector on adata genes order
        src = adata.X[a, :]
        if sparse.isspmatrix(src):
            src = np.asarray(src.todense()).ravel()
        else:
            src = np.asarray(src).ravel()

        X_target[r, :] = src
        real_adata.obs.iat[r, real_adata.obs.columns.get_loc("discrete_label_ct")] = \
            adata.obs.iloc[a]["discrete_label_ct"]

    real_adata.X = X_target.tocsr()
    real_adata.X.eliminate_zeros()

    # Optional: keep the source table in uns for traceability
    real_adata.uns[key_real] = df_real
    
    
    # ensure x, y exist in both
    if not {"x", "y"}.issubset(real_adata.obs.columns):
        raise KeyError("real_adata.obs must contain 'x' and 'y'.")
    if not {"x", "y"}.issubset(adata.obs.columns):
        raise KeyError("adata.obs must contain 'x' and 'y'.")

    # build MultiIndex for fast matching
    real_xy = pd.MultiIndex.from_arrays([real_adata.obs["x"], real_adata.obs["y"]])
    adata_xy = pd.MultiIndex.from_arrays([adata.obs["x"], adata.obs["y"]])

    # mark fixed if (x,y) exists in adata
    real_adata.obs["gene_update"] = [
        "fixed" if xy in adata_xy else "update" for xy in real_xy
    ]

    real_adata.obs["type_update"] = [
        "fixed" if pd.notna(v) and str(v) != "" else "update"
        for v in real_adata.obs["discrete_label_ct"]
    ]
    
    
    
    all_cell = real_adata.obs
    
    res = find_neighbors_for_updates(
        all_cell,
        k=ct_neigh,
        same_type=True,
        type_cols=type_cols,
        type_num=type_num,   # 要求 image_type1 & image_type2 都相同
    )

    
      
        
    # 只对 type_update == 'update' 的细胞做标签传播
    type_out_idx, type_neighbors = res["type_update"]

    # 使用 GPU 版本的标签传播（如果没有 CUDA 会自动回退到 CPU）
    updated_labels, change_history, stuck = propagate_types_iterative_gpu(
        all_cell=all_cell,
        update_out_idx=type_out_idx,
        neighbors_for_update=type_neighbors,
        label_col="discrete_label_ct",
        change_frac_threshold=1e-3,
        max_iters=50,
        verbose=True,
        device="cuda"   # 或者 "cpu"，但建议先试 "cuda"
    )

    # 回写到 all_cell
    all_cell["discrete_label_ct"] = updated_labels

    # 统计信息
    print("Iteration history (number of changes per round):", change_history)
    if len(stuck) > 0:
        print("Number of cells with no available neighbors:", len(stuck))
        
    

    # ==== 配置：用哪些列做“类型” & 用前几列 ====
    type_cols = type_cols  # 或 ("image_type1", "image_type2") 等
    type_num = type_num                 # 1: 只按第一列；2: 按前两列都相同
    k_fallback = k_fallback             # 兜底阶段最多看多少个邻居

    # 调用兜底函数
    updated_labels, filled_count = fallback_fill_na_by_type_knn(
        all_cell=all_cell,
        updated_labels=updated_labels,
        type_cols=type_cols,
        type_num=type_num,
        coord_cols=("x", "y"),
        k_fallback=k_fallback,
        verbose=True,
    )

    # ------- 兜底结束，回写到 all_cell，并统计 NA 数量 -------
    all_cell["discrete_label_ct"] = updated_labels

    print("Iteration history (number of changes per round):", change_history)
    na_after = all_cell["discrete_label_ct"].isna().sum()
    print(f"Number of cells remaining NA after bottom-line analysis: {na_after}")    
    
    
    
    
    real_adata.obs = all_cell
    real_adata_smoothed = laplacian_smooth_gene_expression(
        real_adata,
        label_col="discrete_label_ct",
        update_col="gene_update",
        k=gene_neigh,
        n_iters=gene_iter,
    )
    
    real_adata_smoothed.obs["discrete_label_ct"] = real_adata_smoothed.obs["discrete_label_ct"].astype(str).astype("category")

    
    morest = real_adata_smoothed
    sp = sp_adata_data
    sp = load_and_preprocess_sp(sp, "spot_index")


    # 1) 取 sp 里的映射表：segmentation_label -> spot_index, cell_index
    loc = sp.uns["cell_locations"][["segmentation_label", "spot_index", "cell_index","cell_nums"]].copy()

    # 如果 segmentation_label 有重复（常见：同一个label可能出现多次），先去重
    # 一般一个 segmentation_label 对应一个细胞/核，保留第一条即可
    loc = loc.drop_duplicates(subset=["segmentation_label"], keep="first")

    # 2) 确保两边 segmentation_label 类型一致（非常关键！）
    ms = morest.obs.copy()
    ms["segmentation_label"] = pd.to_numeric(ms["segmentation_label"], errors="coerce")
    loc["segmentation_label"] = pd.to_numeric(loc["segmentation_label"], errors="coerce")

    # 3) 左连接：把 sp 的 spot/cell index 拼到 morest.obs 上
    ms2 = ms.reset_index().merge(
        loc,
        on="segmentation_label",
        how="left",
        suffixes=("", "_sp")
    ).set_index("index")

    # 4) 只对匹配到的细胞进行覆盖（没匹配到的保持原值）
    hit = ms2["spot_index_sp"].notna() & ms2["cell_index_sp"].notna()

    ms2.loc[hit, "spot_index"] = ms2.loc[hit, "spot_index_sp"]
    ms2.loc[hit, "cell_index"] = ms2.loc[hit, "cell_index_sp"]
    ms2.loc[hit, "cell_nums"] = ms2.loc[hit, "cell_nums_sp"]

    # 5) 清理临时列
    ms2 = ms2.drop(columns=["spot_index_sp", "cell_index_sp","cell_nums_sp"])

    # 6) 写回 morest.obs
    morest.obs = ms2

    print(f"Coverage succeeded:{hit.sum()} / {len(hit)} ({hit.mean()*100:.2f}%)")
    
    if output_path is not None:
        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
    morest.write(os.path.join(output_path, "singlecell.h5ad"))
    print(f"interpolation result saved to: {output_path}")
    return morest