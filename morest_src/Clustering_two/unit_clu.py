import numpy as np
import pandas as pd
from scipy import sparse
import scanpy as sc
from anndata import AnnData
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MiniBatchKMeans, MeanShift, OPTICS, SpectralClustering, BisectingKMeans, AffinityPropagation
import os


def _rewrite_cell_locs(df, spot_map, spot_index="spot_index"):
    """
    标准化 cell_locations / cell_locations_all：
    - 备份原 spot 列到 'spot_index_ori'
    - 仅对能在 spot_map 中找到映射的行改名为 'spot_xxx'；其余行保持原样
    - 备份/补齐 'cell_index_ori'
    - 对“已映射”的行重建 cell_index = '{spot_index}_{rank}';
      对“未映射”的行保留原 cell_index 不变
    - 保留所有行（不丢弃未映射）
    """
    import pandas as pd

    df = df.copy()

    if spot_index not in df.columns:
        raise KeyError(
            f"Input spot column '{spot_index}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # 1) 备份原始 spot
    df["spot_index_ori"] = df[spot_index].astype(str).str.strip()

    # 2) 计算映射，但不丢弃未映射
    mapped = df["spot_index_ori"].map(spot_map)            # 映射结果（部分为 NaN）
    mask_mapped = mapped.notna()                           # 仅这些需要改名
    df["spot_index"] = df["spot_index_ori"]                # 先整体保持原名
    df.loc[mask_mapped, "spot_index"] = mapped[mask_mapped]  # 能映射的改成 spot_*

    # 3) 规范/备份 cell_index_ori
    if "cell_index" in df.columns and "cell_index_ori" not in df.columns:
        df["cell_index_ori"] = df["cell_index"].astype(str).str.strip()
    elif "cell_index_ori" in df.columns:
        df["cell_index_ori"] = df["cell_index_ori"].astype(str).str.strip()
    else:
        # 两者都没有时，用索引兜底
        df["cell_index_ori"] = df.index.astype(str)

    # 4) 重建 cell_index：仅对“已映射”的行重建，未映射保持原样
    #    为了稳定性，分组累计计数时只对映射组做
    df["cell_index"] = df["cell_index_ori"]  # 先整体保留原值
    if mask_mapped.any():
        # 在映射后的 'spot_index' 上做分组计数（仅映射子集参与）
        # 构造一个仅含映射子集的序列以保证 rank 连续
        sub = df.loc[mask_mapped, "spot_index"]
        ranks = sub.groupby(sub).cumcount().astype(str)
        new_ids = sub + "_" + ranks
        df.loc[mask_mapped, "cell_index"] = new_ids.values

    return df


def load_and_preprocess_sp(ad_sp, spot_index="spot_index"):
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
    ad_sp.obs_names_make_unique()

    # 3) Build spot_map from original obs_names and rename
    orig_spot_names = ad_sp.obs_names.astype(str)
    ad_sp.obs["spot_index_ori"] = orig_spot_names

    spot_map = {old: f"spot_{i}" for i, old in enumerate(orig_spot_names)}
    new_spot_names = pd.Index([spot_map[s] for s in orig_spot_names], dtype=str)
    ad_sp.obs_names = new_spot_names
    ad_sp.obs["spot_index"] = ad_sp.obs_names.astype(str)  # standardized output name

    # 4) Rewrite specified uns DataFrames with standardized columns
    for key in ["cell_locations"]:
        if key in ad_sp.uns and isinstance(ad_sp.uns[key], pd.DataFrame):
            ad_sp.uns[key] = _rewrite_cell_locs(
                ad_sp.uns[key], spot_map=spot_map, spot_index=spot_index  # spot_index is INPUT column name
            )

    # 5) Build cell_index old->new mapping (prefer cell_locations)
    cell_map_df = None
    if "cell_locations" in ad_sp.uns and isinstance(ad_sp.uns["cell_locations"], pd.DataFrame):
        tmp = ad_sp.uns["cell_locations"][["cell_index_ori", "cell_index"]].drop_duplicates()
        if tmp["cell_index_ori"].is_unique:
            cell_map_df = tmp.rename(columns={"cell_index": "cell_index_new"})
         
    df = ad_sp.uns['cell_locations']
    ad_sp.uns['cell_locations_all'] = df

    mask = df['spot_index'].astype(str).str.startswith("spot")
    if mask.any():
        removed_spots = df[mask].copy()  # 被删除的行
        ad_sp.uns['cell_locations'] = removed_spots
        df_filtered = df[~mask].copy()   # 保留的行
        ad_sp.uns['cell_locations_real'] = df_filtered
        print(f"deleted")
    else:
        print("nothing")
        
    out_df = ad_sp.uns['cell_locations'][['cell_index','image_type1','image_type2']].copy()
    out_df['cell_index'] = out_df['cell_index'].astype(str)
    ad_sp.uns['image_type'] = out_df

    return ad_sp   
