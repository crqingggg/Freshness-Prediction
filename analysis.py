import os

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import r2_score

# ==================== Feature Importance Analysis Functions ====================
def analyze_feature_importance(model, X_test, Y_test, feature_names, batch_size, device='cuda', dir_path=None):
    """分析每个传感器的重要性"""
    print("\n=== Starting Sensor Importance Analysis ===")
    
    model.eval()
    
    # 1. 如果模型有特征注意力，提取权重
    attention_weights = None
    if hasattr(model, 'use_feature_attention') and model.use_feature_attention:
        all_weights = []
        with torch.no_grad():
            for i in range(0, len(X_test), batch_size):
                batch_X = torch.FloatTensor(X_test[i:i+batch_size]).to(device)
                _, feature_weights = model(batch_X, return_attention=True)
                all_weights.append(feature_weights.cpu().numpy())
        
        attention_weights = np.concatenate(all_weights).mean(axis=0)
        df = pd.DataFrame({'sensors':feature_names,'attention_weights':attention_weights}, index=feature_names)
        df.to_csv(f'{dir_path}/attention_weights.csv', index=False)

        print("✓ Model attention weights extracted")
    
    # 2. 基于梯度的重要性
    gradient_importance = compute_gradient_importance(model, X_test[:100], Y_test[:100], device)
    df = pd.DataFrame({'sensors':feature_names,'gradient_importance':gradient_importance}, index=feature_names)
    df.to_csv(f'{dir_path}/gradient_importance.csv', index=False)
    print("✓ Gradient importance computed")
    
    # 3. 排列重要性
    permutation_importance = compute_permutation_importance(
        model, X_test[:200], Y_test[:200], batch_size, device, n_repeats=5
    )
    df = pd.DataFrame({'sensors':feature_names,'permutation_importance':permutation_importance}, index=feature_names)
    df.to_csv(f'{dir_path}/permutation_importance.csv', index=False)
    print("✓ Permutation importance computed")
    
    # 4. 综合重要性
    combined_score = combined_compute(gradient_importance, permutation_importance, attention_weights)
    df = pd.DataFrame({'sensors':feature_names,'combined_score':combined_score}, index=feature_names)
    df.to_csv(f'{dir_path}/combined_importance.csv', index=False)
    print("✓ Combined importance computed")


    return {
        'attention_weights': attention_weights,
        'gradient_importance': gradient_importance,
        'permutation_importance': permutation_importance, 
        'combined_score': combined_score
    }

def compute_gradient_importance(model, X_test, Y_test, device):
    """基于梯度计算特征重要性,损失函数对输入的偏导"""
    model.eval()
    X_sample = torch.FloatTensor(X_test).to(device).requires_grad_(True)
    Y_sample = torch.FloatTensor(Y_test).to(device)
    
    # 前向传播
    if hasattr(model, 'use_feature_attention') and model.use_feature_attention:
        outputs, _ = model(X_sample, return_attention=True)
    else:
        outputs = model(X_sample)
    
    loss = nn.MSELoss()(outputs, Y_sample)
    
    # 反向传播
    loss.backward()
    
    # 计算每个特征的平均梯度幅度
    gradients = X_sample.grad.abs().mean(dim=(0, 1)).cpu().numpy()
    
    return gradients / gradients.sum()

def compute_permutation_importance(model, X_test, Y_test, batch_size, device, n_repeats=5):
    """计算排列重要性"""
    model.eval()
    
    # 基准分数
    baseline_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            batch_X = torch.FloatTensor(X_test[i:i+batch_size]).to(device)
            if hasattr(model, 'use_feature_attention') and model.use_feature_attention:
                outputs, _ = model(batch_X, return_attention=True)
            else:
                outputs = model(batch_X)
            baseline_preds.append(outputs.cpu().numpy())
    
    baseline_preds = np.vstack(baseline_preds)
    baseline_score = r2_score(Y_test.flatten(), baseline_preds.flatten())
    
    importance_scores = []
    n_features = X_test.shape[2]
    
    for feature_idx in range(n_features):
        scores = []
        
        for _ in range(n_repeats):
            # 打乱特定特征
            X_permuted = X_test.copy()
            shuffled = np.random.permutation(X_permuted[:, :, feature_idx].flatten())
            X_permuted[:, :, feature_idx] = shuffled.reshape(X_permuted[:, :, feature_idx].shape)
            
            # 计算新分数
            perm_preds = []
            with torch.no_grad():
                for i in range(0, len(X_permuted), batch_size):
                    batch_X = torch.FloatTensor(X_permuted[i:i+batch_size]).to(device)
                    if hasattr(model, 'use_feature_attention') and model.use_feature_attention:
                        outputs, _ = model(batch_X, return_attention=True)
                    else:
                        outputs = model(batch_X)
                    perm_preds.append(outputs.cpu().numpy())
            
            perm_preds = np.vstack(perm_preds)
            perm_score = r2_score(Y_test.flatten(), perm_preds.flatten())
            scores.append(baseline_score - perm_score)
        
        importance_scores.append(np.mean(scores))
    
    importance_scores = np.array(importance_scores)
    return importance_scores / (importance_scores.sum() + 1e-10)

def combined_compute(gradient_importance, permutation_importance, attention_weights = None):
    """计算综合得分"""
    if attention_weights is not None:
        return (normalize(attention_weights)+normalize(gradient_importance)+normalize(permutation_importance))/3
    else:
        return (normalize(gradient_importance) + normalize(permutation_importance)) / 2

def normalize(arr):
    arr = np.array(arr)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
