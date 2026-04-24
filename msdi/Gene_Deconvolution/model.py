import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.preprocessing import OneHotEncoder
import torch
import torch.nn.functional as F
from scipy import sparse

def initialize_m_logits(S_list, T_sp_list, device="cuda"):
    """
    Initialize M_logits tensors for each cell type.
    Each M_logits_i has shape (n_sp_cells_i, n_sc_cells_i)
    """
    M_logits_list = []
    
    for i, (S_i, T_sp_i) in enumerate(zip(S_list, T_sp_list)):
        n_sp_cells_i = T_sp_i.shape[0]  
        n_sc_cells_i = S_i.shape[0]     
        
        logits = torch.randn(n_sp_cells_i, n_sc_cells_i, dtype=torch.float32, device=device)
        logits = torch.nn.Parameter(logits) 
        M_logits_list.append(logits)
        
    return M_logits_list


def combine_m_logits(M_logits_list, M_mask, celltype_indices):
    """
    Combine M_logits_list into a full matrix M using mask and indices.
    """
    # 初始化大矩阵（与M_mask同形状）
    combined_M = torch.full_like(M_mask, float('-inf'), dtype=torch.float32)
    
    # 填充各细胞类型的区块
    for celltype_idx, m_logits in enumerate(M_logits_list):
        sp_idx = celltype_indices[celltype_idx]['sp_indices']
        sc_idx = celltype_indices[celltype_idx]['sc_indices']
        combined_M[sp_idx[:, None], sc_idx[None, :]] = m_logits
    combined_M[combined_M == float('-inf')] = 0
    return combined_M


def cosine_expression_loss(M_logits_list, S_list, G, T_sp_list, eta=0, device="cuda"):
    G_pred = torch.zeros_like(G, device=device)
    log_term = 0.0
    
    for i, (M_logits, S_i, T_sp_i) in enumerate(zip(M_logits_list, S_list, T_sp_list)):
        M_i = torch.softmax(M_logits, dim=1)
        pred_i = (T_sp_i.T @ M_i) @ S_i
        G_pred += pred_i
        log_term += (M_i * torch.log(M_i)).sum()
        
    cos_sim = F.cosine_similarity(G_pred, G, dim=1)
    # 行方向（每个细胞）相似度
    #cos_sim_row = F.cosine_similarity(G_pred, G, dim=1)
    
    # 列方向（每个基因）相似度
    #cos_sim_col = F.cosine_similarity(G_pred.T, G.T, dim=1)

    # 综合 loss：希望行和列都相似
    #return 1 - (cos_sim_row.mean() + cos_sim_col.mean()) / 2 - eta * log_term
    return 1 - cos_sim.sum() - eta * log_term


def train_mapping(
    M_logits_list, S_list, G, T_sp_list,
    n_epochs=200, lr=1e-2, eta=0, patience=20, device="cuda",
    print_every=50
):
    """
    Optimize M_logits_list with cosine similarity monitoring and early stopping.

    Parameters:
        print_every: Print loss and cosine similarity every N epochs (default: 50)
    """
    optimizer = torch.optim.Adam(M_logits_list, lr=lr)

    best_M_logits_list = None
    best_cos_sim = -float('inf')
    no_improve_epochs = 0

    for epoch in range(n_epochs + 1):
        optimizer.zero_grad()
        loss = cosine_expression_loss(M_logits_list, S_list, G, T_sp_list, eta=eta, device=device)
        loss.backward()
        optimizer.step()

        if epoch % print_every == 0 or epoch == n_epochs:
            with torch.no_grad():
                G_pred = torch.zeros_like(G, device=device)
                for M_logits, S_i, T_sp_i in zip(M_logits_list, S_list, T_sp_list):
                    M_i = torch.softmax(M_logits, dim=1)
                    pred_i = (T_sp_i.T @ M_i) @ S_i
                    G_pred += pred_i
                cos_sim = F.cosine_similarity(G_pred, G, dim=1).mean()

            print(f"Epoch {epoch:3d} | Loss: {loss.item():.6f} | CosineSim: {cos_sim.item():.6f}")

            # Early stopping based on cosine similarity
            if cos_sim.item() > best_cos_sim + 1e-6:
                best_cos_sim = cos_sim.item()
                best_M_logits_list = [M_logits.clone().detach() 
                for M_logits in M_logits_list]
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= patience:
                    print(f"Early stopping at epoch {epoch} (no cosine improvement in {patience} epochs).")
                    break

    return [torch.softmax(M_logits, dim=1) for M_logits in best_M_logits_list]