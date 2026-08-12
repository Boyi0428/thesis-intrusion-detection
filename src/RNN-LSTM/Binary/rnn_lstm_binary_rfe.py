import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, Dropout
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
import warnings
import time
import os

start_time = time.time()
warnings.filterwarnings('ignore')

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

_base_dir = os.path.dirname(os.path.abspath(__file__))
_dataset_dir = os.path.join(_base_dir, '..', '..', '..', 'dataset', 'NSL-KDD')
train_path = os.path.join(_dataset_dir, 'KDDTrain+.arff')
test_path = os.path.join(_dataset_dir, 'KDDTest+.arff')

df_train = load_data(train_path)
df_test = load_data(test_path)

df_combined = pd.concat([df_train, df_test], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"合併後資料集形狀: {df_combined.shape}")

def preprocess(df):
    y = df['class']
    X = df.drop('class', axis=1)
    categorical_cols = ['protocol_type', 'service', 'flag']
    X_encoded = X.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col])
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    y_bin = y.apply(lambda label: 0 if label == 'normal' else 1).values
    return X_scaled, y_bin, X_encoded.columns

print("正在進行資料前處理...")
X_scaled, y_bin, feature_names = preprocess(df_combined)

print("正在執行特徵選擇 (RFE)...")
rfe_start_time = time.time()

estimator = DecisionTreeClassifier(random_state=42)
selector = RFE(estimator, n_features_to_select=22, step=1)
selector = selector.fit(X_scaled, y_bin)

rfe_end_time = time.time()
rfe_time = rfe_end_time - rfe_start_time

selected_features = feature_names[selector.support_]
print(f"原本特徵數量: {X_scaled.shape[1]}")
print(f"被選中的特徵數量: {selector.n_features_}")
print(f"RFE 耗時: {rfe_time:.2f} 秒")
print(f"【RFE 選中的特徵】:\n{selected_features.tolist()}")

X_selected = selector.transform(X_scaled)
X_reshaped = X_selected.reshape((X_selected.shape[0], X_selected.shape[1], 1))
print(f"模型輸入資料形狀: {X_reshaped.shape}")

def build_model(input_shape):
    model = Sequential()
    model.add(SimpleRNN(units=64, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.5))
    model.add(SimpleRNN(units=128, return_sequences=True))
    model.add(Dropout(0.5))
    model.add(LSTM(units=100, return_sequences=False))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cvscores = []
all_fold_histories = []
all_predictions = []
all_true_labels = []

print("開始進行 10-Fold Cross-Validation（RNN+LSTM）...")
cv_start_time = time.time()

fold_no = 1
for train_index, test_index in kfold.split(X_reshaped, y_bin):
    print(f"------------------------------------------------------------------------")
    print(f"Training for fold {fold_no} ...")
    
    X_train_fold, X_test_fold = X_reshaped[train_index], X_reshaped[test_index]
    y_train_fold, y_test_fold = y_bin[train_index], y_bin[test_index]
    
    model = build_model((X_reshaped.shape[1], 1))
    history = model.fit(X_train_fold, y_train_fold, epochs=10, batch_size=64, verbose=2)
    
    scores = model.evaluate(X_test_fold, y_test_fold, verbose=0)
    print(f"Score for fold {fold_no}: {model.metrics_names[1]} of {scores[1]*100:.2f}%")
    cvscores.append(scores[1] * 100)
    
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

print("\n分類報告 (Classification Report):")
print(classification_report(all_true_labels, all_predictions, target_names=['正常 (Normal)', '異常 (Anomaly)']))

print("\n混淆矩陣 (Confusion Matrix):")
print(confusion_matrix(all_true_labels, all_predictions))

end_time = time.time()
total_time = end_time - start_time
minutes = int(total_time // 60)
seconds = int(total_time % 60)

print("\n========================================")
print("RNN+LSTM 10-Fold Cross-Validation 總結：")
print(f"資料集: 合併 Train+Test ({len(y_bin)} 筆)")
print(f"使用特徵數: 22 個 (RFE)")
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
sheet_name = 'rnn_lstm_binary_rfe'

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
