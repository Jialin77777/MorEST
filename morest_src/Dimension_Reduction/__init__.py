from .custom_AE import MyDataset, AE
from .utils_AE import *

import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
import os

def dimensionality_reduction(cell_features, is_show=True, output_dir=None, output_name=None,
                             device="cuda", 
                             batch_size=32, 
                             latent_dim=20,
                             learning_rate=1e-4,
                             epoch_num=100,
                             ):   
    
    """
    What this function does:
        Perform dimensionality reduction on cell-level features using an AutoEncoder (AE):
        1) Standardize the input features with `StandardScaler`;
        2) Build a PyTorch `DataLoader`;
        3) Train an AE model to compress high-dimensional features into `latent_dim`;
        4) Output per-cell low-dimensional embeddings, and optionally save embeddings and training losses/plots.

    Args:
        cell_features: DataFrame / ndarray, input cell feature matrix (rows=cells, columns=features)
        is_show: bool, whether to display progress and save outputs (effective when `output_dir` is provided)
        output_dir: str, output directory path (used to save embeddings, losses, and loss curve plots)
        output_name: str, an output name flag (used to decide whether to write embeddings; file name is 'AE.csv')
        device: str, training device (e.g., "cuda" or "cpu")
        batch_size: int, batch size for the DataLoader
        latent_dim: int, latent dimension of the AE (i.e., reduced feature dimension)
        learning_rate: float, learning rate for the Adam optimizer
        epoch_num: int, number of training epochs

    Returns:
        result_df: DataFrame, low-dimensional embeddings produced by the AE (aligned with `cell_features` index)
    """
    
       
    if output_dir is not None and is_show:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        # model_output_path = os.path.join(output_dir, 'model_result')
        # if not os.path.exists(model_output_path):
        #     os.makedirs(model_output_path, exist_ok=True)
    
    ## 加载数据
    data = cell_features
    scaler = StandardScaler()
    data_standardized = scaler.fit_transform(data)

    features = torch.from_numpy(data_standardized.astype('float32'))
    dataset = MyDataset(features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    ## 加载模型, 损失函数, 优化器
    device = torch.device(device)
    model = AE(data.shape[1], latent_dim).to(device)
    loss_fn= torch.nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    ## 训练
    model.train()
    loss_train_list = []
    loss_test_list = []
    for epoch in range(epoch_num):
        train(dataloader, device, model, loss_fn, optimizer, epoch, loss_train_list)
        # torch.save(model.state_dict(), os.path.join(model_output_path, f'AE_{epoch}.pth'))

    ## 保存结果
    model.eval()
    with torch.no_grad():
        features_d = features.to(device)
        result = model.embed(features_d)
        result_df = pd.DataFrame(result.cpu().numpy(), index=data.index)
        if output_dir is not None and is_show:
            if output_name is not None:
                result_df.to_csv(os.path.join(output_dir, 'AE.csv'))
    
    if output_dir is not None and is_show:
        df = pd.DataFrame({
            'train_loss': loss_train_list,
        })
        df.to_csv(os.path.join(output_dir, 'loss.csv'))
        plot_Loss(loss_train_list, loss_test_list, output_dir)
    print("AE is completed")
    return result_df

def merge_features(output_dir=None, output_name=None, *dataframes):
    
    """
    What this function does:
        Normalize and concatenate multiple feature DataFrames (column-wise) to form a single merged feature matrix.

    Args:
        output_dir: str, output directory path (used by `normalize_and_concat` if it supports saving outputs)
        output_name: str, output name identifier passed to `normalize_and_concat`
        *dataframes: variable-length arguments, multiple DataFrames to be merged (typically with aligned row indices)

    Returns:
        concatenated_df: DataFrame, the normalized and concatenated feature matrix
    """
    
    concatenated_df = normalize_and_concat(dataframes, output_name, output_dir)
    return concatenated_df