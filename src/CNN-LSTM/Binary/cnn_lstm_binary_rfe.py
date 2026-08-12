import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Dropout
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
import warnings
import time
import os

# 記錄開始時間
start_time = time.time()

# 忽略警告訊息
warnings.filterwarnings('ignore')

# 定義 NSL-KDD 資料集的欄位名稱
columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'class'
]

def load_data(path):
    print(f"正在從 {path} 讀取資料...")
    with open(path, 'r') as f:
        lines = f.readlines()
    
    data_start_line = 0
    for i, line in enumerate(lines):
        if line.strip().lower() == '@data':
            data_start_line = i + 1
            break
            
    df = pd.read_csv(path, header=None, skiprows=data_start_line, names=columns)
    return df

# 設定訓練集與測試集的路徑
_base_dir = os.path.dirname(os.path.abspath(__file__))
_data_dir = os.path.join(_base_dir, '..', '..', '..', 'dataset', 'NSL-KDD')
train_path = os.path.join(_data_dir, 'KDDTrain+.arff')
test_path = os.path.join(_data_dir, 'KDDTest+.arff')

# 載入資料
df_train = load_data(train_path)
df_test = load_data(test_path)

# 合併資料集以進行交叉驗證
df_combined = pd.concat([df_train, df_test], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"合併後資料集形狀: {df_combined.shape}")

# 資料前處理函式
def preprocess(df):
    # 分離特徵 (X) 與 標籤 (y)
    y = df['class']
    X = df.drop('class', axis=1)
    
    # 定義需要編碼的類別特徵
    categorical_cols = ['protocol_type', 'service', 'flag']
    
    # 使用 Label Encoding (標籤編碼) - 符合論文設定
    X_encoded = X.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col])
    
    # 特徵縮放 (Normalization)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    # 標籤編碼：二元分類 (正常 vs 異常)
    def encode_label(label):
        if label == 'normal':
            return 0 # 正常
        else:
            return 1 # 異常 (攻擊)
            
    y_bin = y.apply(encode_label).values
    
    return X_scaled, y_bin, X_encoded.columns

print("正在進行資料前處理...")
X_scaled, y_bin, feature_names = preprocess(df_combined)

# 特徵選擇 (Feature Selection) - 使用 RFE
print("正在執行特徵選擇 (RFE)... 這可能需要一點時間")
rfe_start_time = time.time()

estimator = DecisionTreeClassifier(random_state=42)
selector = RFE(estimator, n_features_to_select=22, step=1)  # 改為 22 個特徵

# 進行特徵篩選 (Fit)
selector = selector.fit(X_scaled, y_bin)

rfe_end_time = time.time()
rfe_time = rfe_end_time - rfe_start_time

# 取得被選中的特徵
selected_mask = selector.support_
selected_features = feature_names[selected_mask]

print(f"原本特徵數量: {X_scaled.shape[1]}")
print(f"被選中的特徵數量: {selector.n_features_}")
print(f"RFE 耗時: {rfe_time:.2f} 秒")
print(f"【RFE 選中的特徵如下】:\n{selected_features.tolist()}")

# 轉換資料 (只保留選中的特徵)
X_selected = selector.transform(X_scaled)

# 重塑資料形狀以符合 CNN-LSTM 輸入要求
X_reshaped = X_selected.reshape((X_selected.shape[0], X_selected.shape[1], 1))
print(f"模型輸入資料形狀: {X_reshaped.shape}")

# 建立混合 CNN-LSTM 模型
def build_model(input_shape):
    model = Sequential()
    
    # CNN 層：用於提取局部特徵
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape, padding='same'))
    model.add(MaxPooling1D(pool_size=2)) # 最大池化層
    model.add(Dropout(0.5)) # Dropout 防止過擬合
    
    # 第二層 CNN
    model.add(Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.5))
    
    # LSTM 層：用於捕捉時序依賴性
    model.add(LSTM(units=100, return_sequences=False))
    model.add(Dropout(0.5))
    
    # 輸出層：全連接層
    model.add(Dense(1, activation='sigmoid'))
    
    # 編譯模型
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 10-Fold Cross Validation
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cvscores = []
all_fold_histories = []

# 儲存所有折的預測結果與真實標籤
all_predictions = []
all_true_labels = []

print("開始進行 10-Fold Cross-Validation...")
cv_start_time = time.time()

fold_no = 1
for train_index, test_index in kfold.split(X_reshaped, y_bin):
    print(f"------------------------------------------------------------------------")
    print(f"Training for fold {fold_no} ...")
    
    X_train_fold, X_test_fold = X_reshaped[train_index], X_reshaped[test_index]
    y_train_fold, y_test_fold = y_bin[train_index], y_bin[test_index]
    
    # 建立模型
    model = build_model((X_reshaped.shape[1], 1))
    
    # 訓練模型
    history = model.fit(
        X_train_fold, y_train_fold,
        epochs=10,
        batch_size=64,
        verbose=2
    )
    
    # 評估模型
    scores = model.evaluate(X_test_fold, y_test_fold, verbose=0)
    print(f"Score for fold {fold_no}: {model.metrics_names[1]} of {scores[1]*100:.2f}%")
    cvscores.append(scores[1] * 100)
    
    # 收集預測結果
    y_pred_prob = model.predict(X_test_fold, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    all_predictions.extend(y_pred)
    all_true_labels.extend(y_test_fold)
    
    fold_no += 1

cv_end_time = time.time()
cv_time = cv_end_time - cv_start_time

print("------------------------------------------------------------------------")
print(f"平均準確率 (Mean Accuracy): {np.mean(cvscores):.2f}% (+/- {np.std(cvscores):.2f}%)")
print("------------------------------------------------------------------------")

# 生成整體分類報告
print("\n分類報告 (Classification Report):")
print(classification_report(all_true_labels, all_predictions, target_names=['正常 (Normal)', '異常 (Anomaly)']))

print("\n混淆矩陣 (Confusion Matrix):")
print(confusion_matrix(all_true_labels, all_predictions))

# 計算總耗時
end_time = time.time()
total_time = end_time - start_time
minutes = int(total_time // 60)
seconds = int(total_time % 60)

print("\n========================================")
print("10-Fold Cross-Validation 總結：")
print(f"資料集: 合併 Train+Test ({len(y_bin)} 筆)")
print(f"使用特徵數: 22 個 (RFE篩選)")
print(f"平均準確率: {np.mean(cvscores):.2f}%")
print(f"\n時間統計：")
print(f"  RFE 特徵選擇: {rfe_time:.2f} 秒")
print(f"  Cross-Validation: {cv_time:.2f} 秒")
print(f"  總耗時: {minutes} 分 {seconds} 秒 ({total_time:.2f} 秒)")
print("========================================")

# ===================== 將結果存入 Excel 檔案 =====================
from datetime import datetime
from openpyxl import load_workbook, Workbook

output_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(output_dir, 'results.xlsx')
sheet_name = 'cnn_lstm_binary_rfe'

_report = classification_report(
    all_true_labels, all_predictions,
    target_names=['Normal', 'Anomaly'],
    output_dict=True
)
_cm = confusion_matrix(all_true_labels, all_predictions)

_headers = ['執行時間']
_values  = [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]

for _i in range(10):
    _headers.append(f'Fold {_i+1} Acc(%)')
    _values.append(round(cvscores[_i], 4))

_headers.append('Accuracy')
_values.append(round(_report['accuracy'], 4))

_anomaly_metrics = _report['Anomaly']
_headers += ['Precision', 'Recall', 'F1-Score']
_values  += [round(_anomaly_metrics['precision'], 4), round(_anomaly_metrics['recall'], 4), round(_anomaly_metrics['f1-score'], 4)]

_headers += ['TN', 'FP', 'FN', 'TP']
_values  += [int(_cm[0][0]), int(_cm[0][1]), int(_cm[1][0]), int(_cm[1][1])]

_headers.append('Support')
_values.append(int(_report['weighted avg']['support']))

_headers += ['RFE Time(s)', 'CV Time(s)', 'Total Time(s)']
_values  += [round(rfe_time, 2), round(cv_time, 2), round(total_time, 2)]

if os.path.exists(excel_path):
    _wb = load_workbook(excel_path)
else:
    _wb = Workbook()
    if 'Sheet' in _wb.sheetnames:
        del _wb['Sheet']

if sheet_name not in _wb.sheetnames:
    _ws = _wb.create_sheet(title=sheet_name)
    _ws.append(_headers)
else:
    _ws = _wb[sheet_name]

_ws.append(_values)
_wb.save(excel_path)
print(f"\n結果已附加至: {excel_path} (工作表: {sheet_name})")
