import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model_2 import *
from data import *
import numpy as np
import pandas as pd
import csv
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            preds.append(pred.cpu())
            targets.append(y.cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    mse = np.mean((preds - targets) ** 2)
    return mse

def objective(trial, sheet):
    # 超参数空间
    hidden = trial.suggest_int("hidden", 64, 256)
    # num_layers = trial.suggest_int("num_layers", 1, 3)
    # n_heads = trial.suggest_int("n_heads", 2, 8)
    # dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)

    # # memory_size 必须为 n_heads 的整数倍
    # multiplier = trial.suggest_int("head_mult", 4, 16)  # 确保是 n_heads 倍数
    # hidden_size = n_heads * multiplier

    try:
        model = DA_RNN(
            feature=11,
            hidden=hidden,
            step=9,
        ).to(device)
    except AssertionError:
        return float("inf")  # 避免embed_dim除不尽时崩溃

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()


    # 准备数据
    X, Y, scaler_X, feature_columns  = prepare_multi_output_data("test.xlsx", sheet, output_hours=9, window_size=60)
    X_train, Y_train, X_val, Y_val, X_test, Y_test = uniform_block_split_multi(X, Y, n_blocks=8)

    train_loader = DataLoader(MultiOutputDataset(X_train, Y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(MultiOutputDataset(X_val, Y_val), batch_size=64)

    for epoch in range(10):  # 可增加轮数
        train(model, train_loader, optimizer, criterion)

    return validate(model, val_loader, criterion)

# 加载所有sheet
file_path = "test.xlsx"
xls = pd.ExcelFile(file_path)
sheet_names = xls.sheet_names

save_path = "best_params.csv"
header_written = not os.path.exists(save_path)

# 遍历每个sheet
for sheet in sheet_names:
    print(f"🚀 Tuning sheet: {sheet}")
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, sheet), n_trials=30)
    
    print(f"✅ Best parameters for {sheet}:")
    print(study.best_params)
    with open(save_path, mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=["sheet"] + list(study.best_params.keys()))
        
        if not header_written:
            writer.writeheader()
        
        row = {"sheet": sheet}
        row.update(study.best_params)
        writer.writerow(row)
