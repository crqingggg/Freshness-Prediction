import matplotlib
matplotlib.use('Agg')  # 浣跨敤鏃燝UI鍚庣��锛岀洿鎺ヤ繚瀛樺浘鐗�
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from data import *
from model import *
from analysis import *
from train import  *  
from plot import *

# ==================== Main Function (娣诲姞鐗瑰緛鍒嗘瀽) ====================
def main():
    print("=== Advanced Multi-Output Time Series Prediction System ===")
    print("=== Using Hierarchical Temporal Memory Network ===")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_all_seeds(71)

    print(f"浣跨敤璁惧��: {device}")
    print(f"Random seed set: 42")
    print(f"CUDNN deterministic mode: {torch.backends.cudnn.deterministic}")
    output_hours = 9

    file_path = "test.xlsx"
    # 璇诲彇鎵€鏈� sheet 鍚嶇О
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names  # 鑾峰彇鎵€鏈� sheet 鍚�

   

    # 璇诲彇CSV鏂囦欢锛屽亣璁惧凡鍦ㄤ富寰�鐜�澶栬�诲彇涓€娆�
    param_df = pd.read_csv("best_params.csv")

    

   


    # 閬嶅巻姣忎釜 sheet
    for sheet in sheet_names:
        if sheet not in ["8.Skirt_meat"]:
            continue

        # 1. 鍑嗗�囨暟鎹�
        X, Y, scaler_X, feature_columns = prepare_multi_output_data(
            file_path, sheet, output_hours=output_hours, window_size=60,
        )
        
        # 2. 浣跨敤鍧楀垝鍒�
        X_train, Y_train, X_val, Y_val, X_test, Y_test = uniform_block_split_multi(X, Y, n_blocks=8)

        # 鍦ㄥ惊鐜�鍐呮牴鎹� sheet 鍚嶈幏鍙栨渶浣冲弬鏁�
        params = param_df[param_df["sheet"] == sheet].iloc[0]

        #  # 瑙ｅ寘鍙傛暟锛堟寜浣犵殑鍒楀悕锛�
        # memory_size = int(params["memory_size"])        # 娉ㄦ剰鍙�鑳芥槸 float锛岄渶瑕佽浆 int
        # num_layers = int(params["num_layers"])
        # n_heads = int(params["n_heads"])
        # dropout = float(params["dropout"])
        lr = float(params["lr"])
        # head_mult = int(params["head_mult"])
        hidden = int(params["hidden"])
        print("lr:", lr, "hidden:", hidden)

        # 3. 璁�缁冩ā鍨嬶紙浣跨敤鐗瑰緛娉ㄦ剰鍔涳級
        model, history = train_model(
            X_train, Y_train, X_val, Y_val,
            input_size=len(feature_columns),
            n_outputs=output_hours,
            num_epochs=100,
            hidden_size=hidden,
            dropout=0.2,
            num_layers=2,
            batch_size=32,
            learning_rate=lr,
            use_feature_attention=True  # Enable feature attention
        )

        dir_path =  f"main_model_3/{sheet}"

        # 4. 淇濆瓨閲嶈�佹€�
        # 鍒ゆ柇鐩�褰曟槸鍚﹀瓨鍦�
        if not os.path.exists(dir_path):
            os.makedirs(f"{dir_path}/importance", exist_ok=True)
            print(f"鐩�褰� {dir_path}/importance 鍒涘缓鎴愬姛锛�")
        else:
            print(f"鐩�褰� {dir_path}/importance 宸茬粡瀛樺湪锛�")

        analyze_feature_importance(
            model, X_test, Y_test, feature_columns, batch_size=32, device=device, dir_path=f"{dir_path}/importance"
        )

        #5. 璇勪及妯″瀷
        predictions, targets, metrics = evaluate_model(model, X_test, Y_test, n_outputs=output_hours)
        

        if not os.path.exists(dir_path):
            os.mkdir(dir_path)
            print(f"鐩�褰� {dir_path} 鍒涘缓鎴愬姛锛�")
        else:
            print(f"鐩�褰� {dir_path} 宸茬粡瀛樺湪锛�")

        plot_predictions_by_hour(predictions, targets, metrics, dir_path, output_hours=output_hours)

        df = pd.DataFrame(history)
        
        df.to_csv(os.path.join(dir_path, 'history.csv'), index=False)

        # result = {}
        # for i in range(output_hours):
        #     result[f"{i+1} Hour prediction"] = predictions[:, i]
        #     result[f"{i+1} Hour target"] = targets[:, i]

        # df = pd.DataFrame(result)#(240,10)
        # df.to_csv(f'{dir_path}/result.csv', index=False)

        df = pd.DataFrame(metrics).T
        df.to_csv(f'{dir_path}/metrics.csv', index_label='Hour')
        
        
# ==================== Run the code ====================
if __name__ == "__main__":
    main()