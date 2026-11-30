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


def _get_positions(df):
    """返回 positions ndarray (N,2/3) 与使用的维度数。"""
    if "z" in df.columns and df["z"].dtype.kind in ("f", "i"):
        return df[["x","y","z"]].to_numpy(), 3
    return df[["x","y"]].to_numpy(), 2



from typing import Tuple, Optional, Dict, List
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def find_neighbors_for_updates(
    cell_df: pd.DataFrame,
    target_cols: Tuple[str, ...] = ("type_update",),  # 默认只用 type_update
    target_value: str = "update",
    same_type: bool = True,
    k: Optional[int] = None,      # 固定 k 邻居（二选一）
    q: Optional[float] = None,    # 分位数半径（二选一，0~1）
    p: int = 2,
    include_self: bool = False,
    type_cols: Tuple[str, ...] = ("image_type",),  # 用哪些列做“类型”约束
    type_num: int = 1,                             # 使用前几个类型列（1 或 2）
) -> Dict[str, Tuple[np.ndarray, List[np.ndarray]]]:
    """
    对 target_cols 中的每一列（比如 'type_update'）：
      - 选出 cell_df[col] == target_value 的细胞作为“待更新点”
      - 在空间上找邻居（kNN 或分位数半径）
      - 若 same_type=True，则要求在前 type_num 个 type_cols 上取值都与中心细胞相同

    返回:
      {
        col_name: (out_indices, neighbors_for_out),
        ...
      }
      其中:
        out_indices: np.ndarray[int]，待更新细胞在 cell_df 中的行号
        neighbors_for_out: List[np.ndarray]，长度与 out_indices 一致，
                           每个元素是该细胞的邻居行号数组
    """
    assert (k is None) ^ (q is None), "k 和 q 需二选一（只能给一个）"
    assert type_num >= 1 and type_num <= len(type_cols), "type_num 需在 1..len(type_cols) 之间"

    # 位置
    pos, _ = _get_positions(cell_df)

    # 预取类型列（最多前 type_num 个）
    type_arrays: List[np.ndarray] = []
    for col in type_cols[:type_num]:
        if col not in cell_df.columns:
            raise ValueError(f"type_cols 中的列 '{col}' 不在 cell_df 中")
        type_arrays.append(np.asarray(cell_df[col]))

    tree = cKDTree(pos)
    results: Dict[str, Tuple[np.ndarray, List[np.ndarray]]] = {}

    for col in target_cols:
        if col not in cell_df.columns:
            results[col] = (np.array([], dtype=int), [])
            continue

        # 用 str 避免 pandas StringDtype 的坑
        out_mask = (cell_df[col].astype(str) == target_value).to_numpy()
        out_idx = np.where(out_mask)[0]
        if out_idx.size == 0:
            results[col] = (out_idx, [])
            continue

        neigh_list: List[np.ndarray] = []
        for oi in out_idx:
            center = pos[oi]

            # --- 空间邻居 ---
            if k is not None:
                _, idx = tree.query(center, k=k, p=p)
                idx = np.atleast_1d(idx).astype(int)
                if not include_self:
                    idx = idx[idx != oi]
            else:
                d = np.linalg.norm(pos - center, ord=p, axis=1)
                if include_self:
                    r = np.quantile(d, q)
                    idx = np.where(d <= r)[0]
                else:
                    nz = d[d > 0]
                    if nz.size == 0:
                        idx = np.array([], dtype=int)
                    else:
                        r = np.quantile(nz, float(q))
                        idx = np.where((d <= r) & (np.arange(len(d)) != oi))[0]

            # --- 类型约束：前 type_num 个 type_cols 都相同 ---
            if same_type and idx.size > 0:
                mask = np.ones(idx.shape[0], dtype=bool)
                for arr in type_arrays:
                    mask &= (arr[idx] == arr[oi])
                idx = idx[mask]

            neigh_list.append(idx.astype(int))

        results[col] = (out_idx, neigh_list)

    return results




def propagate_types_iterative_simple(
    all_cell: pd.DataFrame,
    update_out_idx: np.ndarray,
    neighbors_for_update: list,          # 与 update_out_idx 一一对应，每个元素是邻居的 all_cell 行号
    label_col: str = "discrete_label_ct",
    change_frac_threshold: float = 1e-3, # 迭代收敛阈值（变更比例）
    max_iters: int = 50,                 # 最多迭代轮数
    verbose: bool = True
):
    """
    直接迭代：每一轮都按邻居多数投票更新 update_out_idx 对应细胞的标签，
    直到变更比例 < 阈值 或 达到最大迭代轮数。

    返回：
      est_labels: pd.Series（和 all_cell[label_col] 等长），更新后的标签
      history:    每轮变更的数量列表
      stuck:      最终仍为 NaN 的目标点索引（可能为空）
    """
    # 当前标签估计（工作副本）
    est = all_cell[label_col].astype("string").str.strip().copy()
    n_target = len(update_out_idx)

    history = []

    for it in range(1, max_iters + 1):
        changes = 0
        new_est = est.copy()

        # 遍历所有“需要更新”的目标点
        for rel, oi in enumerate(update_out_idx):
            neigh = neighbors_for_update[rel]
            if len(neigh) == 0:
                continue

            # 看邻居的当前标签（上一轮 est 的状态），忽略 NaN
            neigh_labels = est.iloc[neigh].dropna()
            if neigh_labels.empty:
                continue

            # 邻居多数投票结果
            best_k = neigh_labels.value_counts().idxmax()

            cur = est.iloc[oi]

            # 规则：如果当前为 NaN，或与邻居多数不同，则更新
            if pd.isna(cur) or (str(best_k) != str(cur)):
                new_est.iloc[oi] = best_k
                changes += 1

        # 一轮结束，更新整体标签
        est = new_est
        frac = changes / max(1, n_target)
        history.append(changes)

        if verbose:
            print(f"[Iter] {it}: changed {changes} ({frac:.4%})")

        # 收敛判断
        if frac < change_frac_threshold:
            if verbose:
                print(f"[Stop] change fraction {frac:.4%} < threshold {change_frac_threshold:.4%}")
            break

    # 最后统计一下：哪些目标点最终还是 NaN（可能是完全看不到有标签的邻居）
    stuck_mask = est.iloc[update_out_idx].isna().to_numpy()
    stuck_idx = update_out_idx[stuck_mask]

    if verbose and stuck_idx.size > 0:
        print(f"[Warn] {stuck_idx.size} target cells remain NaN (no effective labeled neighbors).")

    return est, history, stuck_idx

def laplacian_smooth_gene_expression(
    adata,
    label_col: str = "discrete_label_ct",
    update_col: str = "gene_update",
    k: int = 100,
    n_iters: int = 10,
):
    """
    在 GPU 上对基因表达做拉普拉斯平滑迭代：
      - 先删除 label_col 为 NA 的细胞
      - U = (update_col == 'update') 的细胞作为待更新节点
      - 仅在同一 label_col 内找 k 个最近邻，构建权重 w_ij
      - 对 U 中的细胞做 n_iters 轮 f^{t+1}_i = sum_j w_ij f^t_j
    
    结果写回 adata.X，返回处理后的子集 adata_sub（只包含 label_col 非 NA 的细胞）
    """

    # ---------- 0. 过滤掉没有类型的细胞 ----------
    adata_sub = adata.copy()
    labels_str = (
        adata_sub.obs[label_col]
        .astype("string")
        .str.strip()
    )
    mask_notna = labels_str.notna()
    print(f"[Filter] {label_col} Non-empty cell count: {mask_notna.sum()} / {adata_sub.n_obs}")
    adata_sub = adata_sub[mask_notna].copy()
    labels_str = labels_str[mask_notna]

    # ---------- 1. 找到需要更新基因的细胞 ----------
    update_flag = (
        adata_sub.obs[update_col]
        .astype("string")
        .str.strip()
    )
    target_mask = (update_flag == "update")
    target_idx = np.where(target_mask.values)[0]
    print(f"[Gene-update] Number of cells requiring expression update: {len(target_idx)}")
    if len(target_idx) == 0:
        print("[Gene-update] No cells need updating. Return directly.")
        return adata_sub

    # ---------- 2. 准备坐标 & 表达矩阵，上 GPU ----------
    def _get_pos_adata(ad):
        if "z" in ad.obs.columns and ad.obs["z"].dtype.kind in ("f", "i"):
            return ad.obs[["x", "y", "z"]].to_numpy(np.float32)
        return ad.obs[["x", "y"]].to_numpy(np.float32)

    if hasattr(adata_sub.X, "A"):  # 稀疏
        X_np = adata_sub.X.A.astype(np.float32)
    else:
        X_np = np.asarray(adata_sub.X, dtype=np.float32)

    pos_np = _get_pos_adata(adata_sub)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] using {device}")

    X_cur = torch.from_numpy(X_np).to(device)      # (N, G)
    pos = torch.from_numpy(pos_np).to(device)      # (N, D)

    # ---------- 3. 按细胞类型分组，预计算邻居 & 权重 ----------
    labels_cat = labels_str.astype("category")
    label_codes = labels_cat.cat.codes.to_numpy()
    unique_codes = np.unique(label_codes)

    target_idx_set = set(target_idx)

    # 对每个类型，存一份结构，后面迭代反复用
    type_structs = []

    for code in unique_codes:
        idx_type = np.where(label_codes == code)[0]   # 这一类的全局 index
        if idx_type.size == 0:
            continue

        # 这类中需要更新的细胞（全局 index）
        mask_type_target = np.array([i in target_idx_set for i in idx_type])
        idx_type_target = idx_type[mask_type_target]
        if idx_type_target.size == 0:
            continue

        Nt = idx_type.size
        if Nt <= 1:
            # 这类只有一个细胞，没法用邻居平滑
            continue

        # 组内相对 index 映射
        global_to_rel = {g: r for r, g in enumerate(idx_type)}
        rel_target_idx = torch.tensor(
            [global_to_rel[g] for g in idx_type_target],
            device=device,
            dtype=torch.long,
        )  # (M,)

        pos_t = pos[idx_type]  # (Nt, D)

        # 目标细胞坐标
        pos_target = pos_t[rel_target_idx]  # (M, D)

        # 距离矩阵 (M, Nt)
        dist = torch.cdist(pos_target, pos_t, p=2)

        # 把 self 距离变成极大，避免被选为邻居
        row_idx = torch.arange(dist.size(0), device=device).unsqueeze(1)
        col_idx = rel_target_idx.view(-1, 1)
        dist[row_idx, col_idx] = 1e9

        # kNN
        k_use = min(k, Nt - 1)
        knn_dist, knn_idx_rel = torch.topk(
            dist, k=k_use, dim=1, largest=False
        )  # (M, k_use)

        # 高斯权重
        r_i = knn_dist[:, -1:].clone()
        eps = 1e-6
        r_i = torch.clamp(r_i, min=eps)

        w = torch.exp(- (knn_dist ** 2) / (2.0 * (r_i ** 2)))  # (M, k_use)
        w_sum = w.sum(dim=1, keepdim=True)
        w = w / w_sum

        type_structs.append(
            dict(
                idx_type=torch.tensor(idx_type, device=device, dtype=torch.long),
                idx_type_target=torch.tensor(idx_type_target, device=device, dtype=torch.long),
                rel_target_idx=rel_target_idx,
                knn_idx_rel=knn_idx_rel,
                w=w,
            )
        )

    print(f"[Precompute] {len(type_structs)} cell types are involved in smoothing")

    # ---------- 4. 迭代拉普拉斯平滑 ----------
    with torch.no_grad():
        for it in range(1, n_iters + 1):
            X_next = X_cur.clone()
            changed = 0

            for ts in type_structs:
                idx_type = ts["idx_type"]             # (Nt,)
                idx_type_target = ts["idx_type_target"]  # (M,)
                knn_idx_rel = ts["knn_idx_rel"]       # (M, k)
                w = ts["w"]                           # (M, k)

                # 当前这一类型所有细胞的表达
                X_t = X_cur[idx_type]                 # (Nt, G)

                # 取邻居表达 (M, k, G)
                X_neigh = X_t[knn_idx_rel]            # (M, k, G)
                w_expanded = w.unsqueeze(-1)          # (M, k, 1)

                # 加权平均
                X_smoothed = (w_expanded * X_neigh).sum(dim=1)  # (M, G)

                # 写回：只更新这一类中的 target 细胞
                X_next[idx_type_target] = X_smoothed
                changed += idx_type_target.numel()

            X_cur = X_next
            print(f"[Iter {it}] Update cell count (excluding fixed boundaries): {changed}")

    # ---------- 5. 写回 adata_sub.X ----------
    X_final = X_cur.detach().cpu().numpy().astype(np.float32)
    adata_sub.X = X_final
    print("[Done] Laplacian smoothing Iteration completed.")

    return adata_sub



def propagate_types_iterative_gpu(
    all_cell: pd.DataFrame,
    update_out_idx: np.ndarray,
    neighbors_for_update: list,          # 与 update_out_idx 一一对应，每个元素是邻居的 all_cell 行号
    label_col: str = "discrete_label_ct",
    change_frac_threshold: float = 1e-3, # 迭代收敛阈值（变更比例）
    max_iters: int = 50,                 # 最多迭代轮数
    verbose: bool = True,
    device: str = "cuda"                 # 指定 'cuda' 或 'cpu'
):
    """
    使用 PyTorch（可选 GPU）矩阵化多数投票的标签传播版本。

    返回：
      est_labels: pd.Series（和 all_cell[label_col] 等长），更新后的标签
      history:    每轮变更的数量列表
      stuck:      最终仍为 NaN 的目标点索引（可能为空）
    """
    if device == "cuda" and not torch.cuda.is_available():
        if verbose:
            print("[Warn] CUDA is unavailable. The system automatically switches to CPU.")
        device = "cpu"

    # -------- 1. 标签预处理：字符串 -> 整数编码 --------
    raw_labels = all_cell[label_col].astype("string").str.strip()

    # 非空标签类别
    non_na_labels = list(raw_labels.dropna().unique())
    n_classes = len(non_na_labels)

    # 用 Categorical 得到 codes：0..K-1，NaN -> -1
    cat = pd.Categorical(raw_labels, categories=non_na_labels)
    label_codes = cat.codes.astype(np.int64)  # shape (N,)，-1 表示 NaN

    N = len(all_cell)
    update_out_idx = np.asarray(update_out_idx, dtype=np.int64)
    n_target = len(update_out_idx)

    # 映射回字符串用
    idx_to_label = np.array(non_na_labels, dtype=object)

    # 当前标签估计（整型 tensor）
    y_int = torch.as_tensor(label_codes, dtype=torch.long, device=device)

    # -------- 2. 邻居边列表展开：target 相对索引 & 邻居绝对行号 --------
    edge_rows = []
    edge_cols = []

    for rel, oi in enumerate(update_out_idx):
        neigh = neighbors_for_update[rel]
        if len(neigh) == 0:
            continue
        edge_cols.extend(neigh)
        edge_rows.extend([rel] * len(neigh))

    if len(edge_rows) == 0:
        # 没有任何有效邻居，直接返回原标签
        if verbose:
            print("[Info] All target points have no neighbors, and the label remains unchanged.")
        est_series = raw_labels.copy()
        stuck_idx = update_out_idx.copy()
        history = [0]
        return est_series, history, stuck_idx

    edge_rows = torch.as_tensor(edge_rows, dtype=torch.long, device=device)
    edge_cols = torch.as_tensor(edge_cols, dtype=torch.long, device=device)

    # 目标点相对索引 tensor
    t_idx = torch.as_tensor(update_out_idx, dtype=torch.long, device=device)

    # 用于存储邻居标签计数的张量
    counts = torch.zeros((n_target, n_classes), dtype=torch.int32, device=device)

    history = []

    # -------- 3. 迭代更新 --------
    for it in range(1, max_iters + 1):
        # 3.1 计算邻居标签（当前迭代的标签状态）
        neigh_labels = y_int[edge_cols]          # shape (E,)
        valid_mask = neigh_labels >= 0          # 过滤掉 NaN 的邻居（-1）
        if valid_mask.any():
            r_valid = edge_rows[valid_mask]     # 对应的目标点相对索引
            l_valid = neigh_labels[valid_mask]  # 对应的有效标签编号

            # 3.2 在 counts 上统计频数（矩阵化方式）
            counts.zero_()
            # 对每个 (目标点, 标签) 累加 1
            ones = torch.ones_like(r_valid, dtype=counts.dtype, device=device)
            counts.index_put_((r_valid, l_valid), ones, accumulate=True)
        else:
            # 所有邻居都没有标签
            counts.zero_()

        # 3.3 多数投票：每个目标点选择出现次数最多的标签
        max_vals, best_label_idx = counts.max(dim=1)   # shape (n_target,)
        has_vote = max_vals > 0                        # 没有任何有效邻居标签则 False

        # 当前目标点标签
        cur_target_labels = y_int[t_idx]               # shape (n_target,)

        # 更新条件：
        #  - 有有效投票 (has_vote)
        #  - 且当前为 NaN (-1) 或与投票结果不同
        need_update = has_vote & (
            (cur_target_labels < 0) |
            (cur_target_labels != best_label_idx)
        )

        # 3.4 应用更新
        new_target_labels = torch.where(
            need_update,
            best_label_idx,
            cur_target_labels
        )

        changes = (new_target_labels != cur_target_labels).sum().item()
        history.append(changes)

        # 把更新写回全局标签
        y_int[t_idx] = new_target_labels

        frac = changes / max(1, n_target)
        if verbose:
            print(f"[Iter] {it}: changed {changes} ({frac:.4%})")

        # 收敛判断
        if frac < change_frac_threshold:
            if verbose:
                print(f"[Stop] change fraction {frac:.4%} < threshold {change_frac_threshold:.4%}")
            break

    # -------- 4. 收尾：找 stuck cell + 映射回字符串标签 --------
    # CPU 上拿回最终整数标签
    final_codes = y_int.to("cpu").numpy()  # shape (N,)

    # stuck: 最终仍为 -1 的目标点
    stuck_mask = final_codes[update_out_idx] < 0
    stuck_idx = update_out_idx[stuck_mask]

    if verbose and stuck_idx.size > 0:
        print(f"[Warn] {stuck_idx.size} target cells remain NaN (no effective labeled neighbors).")

    # 整数代码 -> 字符串标签（保留 NaN）
    labels_arr = np.empty(N, dtype=object)
    labels_arr[:] = None

    known_mask = final_codes >= 0
    if known_mask.any():
        labels_arr[known_mask] = idx_to_label[final_codes[known_mask]]

    est_series = pd.Series(labels_arr, index=all_cell.index, name=label_col, dtype="string")

    return est_series, history, stuck_idx


from scipy.spatial import cKDTree
import numpy as np
import pandas as pd


def fallback_fill_na_by_type_knn(
    all_cell: pd.DataFrame,
    updated_labels: pd.Series,
    type_cols=("image_type",),    # 用哪些列做“类型”
    type_num: int = 1,            # 只用前几列
    coord_cols=("x", "y"),        # 坐标列
    k_fallback: int = 100,        # 兜底阶段最多看多少个邻居
    verbose: bool = True,
):
    """
    对 updated_labels 中仍为 NA 的细胞做兜底：
    在同类型(type_cols[:type_num])的细胞内，用 KNN + 多数投票填补标签。

    返回：
      new_labels: 填补后的标签（pd.Series）
      filled_count: 本函数填补的 NA 数量
    """
    labels = updated_labels.copy()

    # 当前仍然是 NA 的位置
    na_mask = labels.isna().to_numpy()
    na_idx = np.where(na_mask)[0]
    if verbose:
        print(f"Bottom-up phase: {len (na_idx)} cells with {labels.name} still marked as NA require processing.")

    if len(na_idx) == 0:
        return labels, 0

    # 检查 type 列是否存在
    use_type_cols = list(type_cols[:type_num])
    for col in use_type_cols:
        if col not in all_cell.columns:
            raise ValueError(f"The column '{col}' in type_cols is not in all_cell")

    # 坐标
    coords = all_cell[list(coord_cols)].to_numpy()

    # -------- 按 type_cols 分组，每个 group 只建一次 KDTree --------
    type_df = all_cell[use_type_cols]

    # 生成一个分组键：例如 (image_type,) 或 (image_type1, image_type2)
    # keys 是长度为 N 的 list，每个元素是一个 tuple
    keys = list(zip(*(type_df[col].to_numpy() for col in use_type_cols)))

    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)

    total_filled = 0

    for key, idxs in groups.items():
        idxs = np.asarray(idxs, dtype=int)
        # 这个 group 里面哪些是 NA
        group_na_mask = na_mask[idxs]
        if not group_na_mask.any():
            continue

        group_na_global_idx = idxs[group_na_mask]

        # 在该 group 内建 KDTree（只建一次）
        cluster_coords = coords[idxs]
        tree = cKDTree(cluster_coords)

        k_use = min(k_fallback, len(idxs))
        # 对这一组所有 NA 一次性 query
        dist, loc_idx = tree.query(coords[group_na_global_idx], k=k_use)
        loc_idx = np.atleast_2d(loc_idx)  # 保证 2D

        # 对每个 NA 细胞做多数投票
        for row_i, s in enumerate(group_na_global_idx):
            neigh_local = loc_idx[row_i]           # 在 group 内的相对索引
            neigh_idx = idxs[neigh_local]         # 映射回 all_cell 的绝对行号

            neigh_labels = labels.iloc[neigh_idx].dropna()
            if neigh_labels.empty:
                # 同类型最近的 k 个里也全是 NA，就没法填
                continue

            maj_label = neigh_labels.value_counts().idxmax()
            labels.iloc[s] = maj_label
            na_mask[s] = False
            total_filled += 1

    if verbose:
        print(f"Total NA cell count filled in the bottom-up phase: {total_filled}")

    return labels, total_filled