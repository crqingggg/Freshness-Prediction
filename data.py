import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class MultiOutputDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# ==================== Data Preparation (保持原样) ====================
def prepare_multi_output_data(file_path, sheet, window_size=60, output_hours=12):
    """准备多输出数据"""
    
    df = pd.read_excel(file_path, sheet_name=sheet)

    feature_columns = ['MQ135', 'MQ136', 'MQ137', 'MQ138', 'MQ2', 
                      'MQ3', 'MQ4', 'MQ5', 'MQ6', 'MQ8', 'MQ9']
    
    scaler_X = StandardScaler()
    features = df[feature_columns].values
    features_scaled = scaler_X.fit_transform(features)
    
    tvc_values = df['TVC'].values
    
    X, Y = [], []
    
    max_prediction_minutes = output_hours * 60
    max_index = len(df) - window_size - max_prediction_minutes
    
    for i in range(max_index + 1):
        X_window = features_scaled[i:i + window_size]
        
        # 每小时一个预测目标
        y_targets = []
        for h in range(1, output_hours + 1):
            target_idx = i + window_size + h * 60 - 1
            y_targets.append(tvc_values[target_idx])
        
        X.append(X_window)
        Y.append(y_targets)
    
    X = np.array(X)
    Y = np.array(Y)
    
    print(f"\nData preparation completed:")
    print(f"Number of samples: {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {Y.shape}")
    print(f"TVC range: [{tvc_values.min():.3f}, {tvc_values.max():.3f}]")
    
    return X, Y, scaler_X, feature_columns

def uniform_block_split_multi(X, Y, n_blocks=8, output_hours=12):
    """使用块划分,减轻数据泄露"""
    n_samples = len(X)
    block_size = n_samples // n_blocks
    
    # 打印块信息
    print(f"\nSplitting data into {n_blocks} blocks:")
    for i in range(n_blocks):
        start = i * block_size
        end = (i + 1) * block_size if i < n_blocks - 1 else n_samples
        block_y = Y[start:end]
        print(f"Block {i+1}: Samples {start:4d}-{end:4d}, "
              f"Y range [1h: {block_y[:, 0].min():.3f}-{block_y[:, 0].max():.3f}, "
              f"{output_hours}h: {block_y[:, -1].min():.3f}-{block_y[:, -1].max():.3f}]")
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    for i in range(n_blocks):
        start = i * block_size
        end = (i + 1) * block_size if i < n_blocks - 1 else n_samples
        indices = list(range(start, end))
        
        n = len(indices)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train+n_val])
        test_indices.extend(indices[n_train+n_val:])
    
    # 应用索引
    X_train, Y_train = X[train_indices], Y[train_indices]
    X_val, Y_val = X[val_indices], Y[val_indices]
    X_test, Y_test = X[test_indices], Y[test_indices]
    
    print(f"\nDataset split results:")
    print(f"Training set: {len(X_train)} samples ({len(X_train)/n_samples*100:.1f}%)")
    print(f"Validation set: {len(X_val)} samples ({len(X_val)/n_samples*100:.1f}%)")
    print(f"Test set: {len(X_test)} samples ({len(X_test)/n_samples*100:.1f}%)")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test
