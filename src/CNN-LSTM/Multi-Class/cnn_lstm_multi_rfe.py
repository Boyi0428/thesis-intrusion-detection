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

# 多元分類：攻擊類型對映
ATTACK_MAP = {
    'normal': 'Normal',
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS',
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 'satan': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L',
    'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L',
    'sendmail': 'R2L', 'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L',
    'worm': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L', 'httptunnel': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R',
    'ps': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R',
}
CLASS_NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

def encode_label_mc(label):
    category = ATTACK_MAP.get(label.strip(), 'DoS')
    return CLASS_TO_INT[category]

def load_data(path):
    print(f"正在從 {path} 讀取資料...")
    # .txt files naturally have no headers and contain 43 columns (41 features + 1 label + 1 difficulty level)
    # We usecols=range(42) to drop the difficulty level and match our 42 columns
    return pd.read_csv(path, header=None, usecols=range(42), names=columns)

# 設定訓練集與測試集的路徑
_base_dir = os.path.dirname(os.path.abspath(__file__))
_data_dir = os.path.join(_base_dir, '..', '..', '..', 'dataset', 'NSL-KDD')
train_path = os.path.join(_data_dir, 'KDDTrain+.txt')
test_path = os.path.join(_data_dir, 'KDDTest+.txt')

# 載入資料
df_train = load_data(train_path)
df_test = load_data(test_path)

# 合併資料集以進行交叉驗證
df_combined = pd.concat([df_train, df_test], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"合併後資料集形狀: {df_combined.shape}")

# 資料前處理函式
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

    # 多元分類標籤
    y_mc = y.apply(encode_label_mc).values

    return X_scaled, y_mc, X_encoded.columns

print("正在進行資料前處理...")
X_scaled, y_mc, feature_names = preprocess(df_combined)
print(f"類別分佈: {np.bincount(y_mc)}")

# 特徵選擇 (Feature Selection) - 使用 RFE
print("正在執行特徵選擇 (RFE)... 這可能需要一點時間")
rfe_start_time = time.time()

estimator = DecisionTreeClassifier(random_state=42)
selector = RFE(estimator, n_features_to_select=22, step=1)
selector = selector.fit(X_scaled, y_mc)

rfe_end_time = time.time()
rfe_time = rfe_end_time - rfe_start_time

selected_mask = selector.support_
selected_features = feature_names[selected_mask]

print(f"原本特徵數量: {X_scaled.shape[1]}")
print(f"被選中的特徵數量: {selector.n_features_}")
print(f"RFE 耗時: {rfe_time:.2f} 秒")
print(f"【RFE 選中的特徵如下】:\n{selected_features.tolist()}")

X_selected = selector.transform(X_scaled)
X_reshaped = X_selected.reshape((X_selected.shape[0], X_selected.shape[1], 1))
print(f"模型輸入資料形狀: {X_reshaped.shape}")

# 建立混合 CNN-LSTM 模型（多元分類）
def build_model(input_shape, num_classes):
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape, padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.5))
    model.add(Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.5))
    model.add(LSTM(units=100, return_sequences=False))
    model.add(Dropout(0.5))
    # 多元分類輸出層
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# 10-Fold Cross Validation
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cvscores = []
all_predictions = []
all_true_labels = []

print("開始進行 10-Fold Cross-Validation...")
cv_start_time = time.time()

fold_no = 1
for train_index, test_index in kfold.split(X_reshaped, y_mc):
    print(f"------------------------------------------------------------------------")
    print(f"Training for fold {fold_no} ...")

    X_train_fold, X_test_fold = X_reshaped[train_index], X_reshaped[test_index]
    y_train_fold, y_test_fold = y_mc[train_index], y_mc[test_index]

    model = build_model((X_reshaped.shape[1], 1), NUM_CLASSES)

    history = model.fit(
        X_train_fold, y_train_fold,
        epochs=10,
        batch_size=64,
        verbose=1
    )

    scores = model.evaluate(X_test_fold, y_test_fold, verbose=0)
    print(f"Score for fold {fold_no}: {model.metrics_names[1]} of {scores[1]*100:.2f}%")
    cvscores.append(scores[1] * 100)

    y_pred = np.argmax(model.predict(X_test_fold, verbose=0), axis=1)
    all_predictions.extend(y_pred)
    all_true_labels.extend(y_test_fold)

    fold_no += 1

cv_end_time = time.time()
cv_time = cv_end_time - cv_start_time

print("------------------------------------------------------------------------")
print(f"平均準確率 (Mean Accuracy): {np.mean(cvscores):.2f}% (+/- {np.std(cvscores):.2f}%)")
print("------------------------------------------------------------------------")

print("\n分類報告 (Classification Report):")
print(classification_report(all_true_labels, all_predictions, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES))

print("\n混淆矩陣 (Confusion Matrix):")
_cm = confusion_matrix(all_true_labels, all_predictions)
print(_cm)

# 計算總耗時
end_time = time.time()
total_time = end_time - start_time
minutes = int(total_time // 60)
seconds = int(total_time % 60)

print("\n========================================")
print("10-Fold Cross-Validation 總結（多元分類）：")
print(f"資料集: 合併 Train+Test ({len(y_mc)} 筆)")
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
excel_path = os.path.join(output_dir, 'results_multiclass.xlsx')
sheet_name = 'cnn_lstm_multi_rfe'

_report = classification_report(
    all_true_labels, all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    output_dict=True
)

_headers = ['執行時間']
_values  = [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]

for _i in range(10):
    _headers.append(f'Fold {_i+1} Acc(%)')
    _values.append(round(cvscores[_i], 4))

_headers.append('Accuracy')
_acc = _report.get('accuracy', sum(1 for a, b in zip(all_true_labels, all_predictions) if a == b) / len(all_true_labels))
_values.append(round(_acc, 4))

for cls in CLASS_NAMES:
    _headers += [f'{cls} Precision', f'{cls} Recall', f'{cls} F1-Score']
    _values  += [round(_report[cls]['precision'], 4), round(_report[cls]['recall'], 4), round(_report[cls]['f1-score'], 4)]

_headers.append('Macro F1-Score')
_values.append(round(_report['macro avg']['f1-score'], 4))

_headers.append('Support')
_values.append(int(_report['weighted avg']['support']))

_headers += ['RFE Time(s)', 'CV Time(s)', 'Total Time(s)']
_values  += [round(rfe_time, 2), round(cv_time, 2), round(total_time, 2)]

# ====== 將混淆矩陣 25 個數值加入 Excel ======
for true_idx, true_cls in enumerate(CLASS_NAMES):
    for pred_idx, pred_cls in enumerate(CLASS_NAMES):
        _headers.append(f'CM True {true_cls} Pred {pred_cls}')
        _values.append(int(_cm[true_idx, pred_idx]))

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
