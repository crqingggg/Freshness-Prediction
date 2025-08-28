from data import *
from model import *
from model_2 import *
from analysis import *
from datetime import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import random
import os


def set_all_seeds(seed=42):
    """设置所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def worker_init_fn(worker_id):
    """DataLoader worker初始化"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)




# ==================== Training Function (修改使用新模型) ====================
def train_model(X_train, Y_train, X_val, Y_val, input_size, n_outputs, hidden_size=64, memory_size=128, dropout=0.1,n_heads=4,
                 num_layers=3, num_epochs=100, batch_size=32, learning_rate=0.001, use_feature_attention=True):
    """训练模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    train_dataset = MultiOutputDataset(X_train, Y_train)
    val_dataset = MultiOutputDataset(X_val, Y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                            num_workers=0, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                          num_workers=0, worker_init_fn=worker_init_fn)
    
    # 创建增强版模型（包含特征注意力）
    model = DA_RNN(
        feature=input_size,
        hidden=hidden_size,
        step=n_outputs,
        num_layers=num_layers,
      
       
    ).to(device)
   
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    if use_feature_attention:
        print("✓ Feature attention mechanism enabled")
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, epochs=num_epochs,
        steps_per_epoch=len(train_loader)
    )
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    history = {'train_loss': [], 'val_loss': []}
    
    print("\nStarting training...")
    start_time = datetime.now()
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0
        
        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_Y)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
        
        # 验证
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_Y)
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 每个epoch都输出
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {avg_train_loss:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}, '
              f'Best Val Loss: {best_val_loss:.4f}')
        
        if patience_counter >= 20:
            print(f"\nEarly stopping: validation loss has not improved for 20 epochs")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    training_time = (datetime.now() - start_time).total_seconds()
    print(f"\nTraining completed in: {training_time:.2f} seconds")
    
    return model, history

# ==================== Evaluation Function (保持原样) ====================
def evaluate_model(model, X_test, Y_test, n_outputs):
    """评估模型"""
    test_dataset = MultiOutputDataset(X_test, Y_test)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                           num_workers=0, worker_init_fn=worker_init_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_Y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(batch_Y.numpy())
    
    predictions = np.vstack(all_predictions)
    targets = np.vstack(all_targets)
    
    # 计算每个时间点的指标
    metrics_per_hour = {}
    
    print(f"\n{'Hour':^6} {'RMSE':^8} {'MAE':^8} {'R²':^8} {'MAPE(%)':^8}")
    print("-" * 46)
    
    for h in range(n_outputs):
        hour_predictions = np.array(predictions[:, h])
        hour_targets = np.array(targets[:, h])
        
        mask = hour_targets != 0
        mape_func = lambda y, yhat: np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100 if np.any(mask) else 0


        rmse_fn = lambda y, yhat: np.sqrt(mean_squared_error(y, yhat))
        mae_fn = mean_absolute_error
        r2_fn = r2_score

        rmse, rmse_ci = bootstrap_ci(rmse_fn, hour_targets, hour_predictions)
        mae, mae_ci = bootstrap_ci(mae_fn, hour_targets, hour_predictions)
        r2, r2_ci = bootstrap_ci(r2_fn, hour_targets, hour_predictions)
        mape, mape_ci = bootstrap_ci(mape_func, hour_targets, hour_predictions)

        
        metrics_per_hour[h+1] = {
            'RMSE': f"{rmse:.4f} ± {rmse_ci:.4f}",
            'MAE': f"{mae:.4f} ± {mae_ci:.4f}",
            'R2': f"{r2:.4f} ± {r2_ci:.4f}",
            'MAPE': f"{mape:.4f} ± {mape_ci:.4f}"
        }
        
        print(f"{h+1:^6} {rmse:^8.4f} {mae:^8.4f} {r2:^8.4f} {mape:^8.2f}")
    
    # 计算平均指标
    # avg_rmse = np.mean([m['rmse'] for m in metrics_per_hour.values()])
    # avg_r2 = np.mean([m['r2'] for m in metrics_per_hour.values()])
    
    # print(f"\nAverage RMSE: {avg_rmse:.4f}")
    # print(f"Average R²: {avg_r2:.4f}")
    
    return predictions, targets, metrics_per_hour

def bootstrap_ci(metric_fn, y_true, y_pred, n_resamples=1000, ci=95):
    stats = []
    n = len(y_true)
    for _ in range(n_resamples):
        idx = np.random.choice(n, n, replace=True)
        y_t, y_p = y_true[idx], y_pred[idx]
        try:
            val = metric_fn(y_t, y_p)
            stats.append(val)
        except:
            continue  # 某些指标如 r2 可能在某些样本上出错
    lower = np.percentile(stats, (100 - ci) / 2)
    upper = np.percentile(stats, 100 - (100 - ci) / 2)
    return np.mean(stats), (upper - lower)/2
