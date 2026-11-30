import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import json
import os 


def train(train_dataloader, device, model, loss_fn, optimizer, epoch, loss_train_list):
    loss_all = 0
    for batchidx, x in enumerate(train_dataloader):
        x = x.to(device)
        x_hat = model(x)
        loss = loss_fn(x_hat, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_all += loss
        if batchidx % int(len(train_dataloader)/4) == 0:
            print(f'Train Epoch: {epoch+1} \t[{ batchidx * len(x)}/{len(train_dataloader.dataset)} \t({round(100. * batchidx / len(train_dataloader),2)}%)] \t Loss: {round((loss_all/(batchidx+1)).item(),4)}')
    loss_all /= len(train_dataloader)
    loss_train_list.append(loss_all.item())

def test(test_dataloader, device, model, loss_fn, loss_test_list):
    loss_all = 0
    for x in test_dataloader:
        x = x.to(device)
        x_hat = model(x)
        loss_all += loss_fn(x_hat, x)
    loss_all /= len(test_dataloader)
    loss_test_list.append(loss_all.item())

def plot_Loss(loss_train_list, loss_test_list, output_path):
    plt.plot(loss_train_list, label='train_loss', color='blue')
    if loss_test_list:
        plt.plot(loss_test_list, label='test_loss', color='red')
    plt.xlabel('epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_path, 'loss.pdf'))


def normalize_and_concat(dataframes, output_name=None, output_dir=None):
    scaler = StandardScaler()
    normalized_dfs = []
    
    for df in dataframes:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("All inputs must be pandas DataFrames")
        # df = df.set_index(df.columns[0]) 
        normalized_df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
        normalized_dfs.append(normalized_df)
    
    concatenated_df = pd.concat(normalized_dfs, axis=1)
    
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        if output_name is not None:
            out_path = os.path.join(output_dir, f'{output_name}.csv')
            concatenated_df.to_csv(out_path, index=True)
    
    return concatenated_df