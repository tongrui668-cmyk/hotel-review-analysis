# models1.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import numpy as np
import matplotlib.pyplot as plt
import optuna
import random
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def evaluate_model(model, X_test, y_test, model_name="Model"):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test.values, dtype=torch.long)), batch_size=32)

    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(1)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    print(f"[{model_name} Test Classification Report]\n", classification_report(y_true, y_pred))
    print(f"[{model_name} Test Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    print(f"[{model_name} Test F1 Score] {f1_score(y_true, y_pred, average='macro'):.4f}")

# ========== TextCNN 模型定义 ==========
class TextCNN(nn.Module):
    def __init__(self, embed_dim, num_classes, num_filters=128, dropout=0.5):
        super(TextCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(1, num_filters, kernel_size=4, padding=2)
        self.conv3 = nn.Conv1d(1, num_filters, kernel_size=5, padding=2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * 3, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x1 = torch.relu(self.conv1(x))
        x2 = torch.relu(self.conv2(x))
        x3 = torch.relu(self.conv3(x))
        x1 = torch.max(x1, dim=2)[0]
        x2 = torch.max(x2, dim=2)[0]
        x3 = torch.max(x3, dim=2)[0]
        out = torch.cat((x1, x2, x3), dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

# ========== TextLSTM 模型定义 ==========
class TextLSTM1(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_classes, dropout=0.5):
        super(TextLSTM, self).__init__()
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim*2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)
class TextLSTM(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_classes, dropout=0.5):
        super(TextLSTM, self).__init__()
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim*2, num_classes)
        self._init_weights()
    
    def _init_weights(self):
        torch.manual_seed(42)
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        if out.dim() == 2:
            # 如果 out 是二维的，直接使用整个张量
            out = self.dropout(out)
        else:
            out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out
    # def forward(self, x):
    #     out, _ = self.lstm(x)
    #     out = self.dropout(out[:, -1, :])
    #     return self.fc(out)
    
# ========== 训练模型 ==========
def run_svm_with_test(X, y):
    set_seed(42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_grid = {
        'kernel': ['linear', 'rbf'],
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto']
    }
    grid = GridSearchCV(SVC(), param_grid, scoring='f1_macro', cv=3, verbose=1)
    grid.fit(X_train, y_train)
    print("[Best Params]", grid.best_params_)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    print("[SVM Test Classification Report]\n", classification_report(y_test, y_pred))
    print("[SVM Test Confusion Matrix]\n", confusion_matrix(y_test, y_pred))
    print(f"[SVM Test F1 Score] {f1_score(y_test, y_pred, average='macro'):.4f}")

    return best_model



def train_tuned_cnn1(X_train, y_train, X_val, y_val, num_classes=3):
    set_seed(42)
    def objective(trial):
        num_filters = trial.suggest_categorical("num_filters", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.3, 0.7)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = TextCNN(embed_dim=X_train.shape[1], num_classes=num_classes, num_filters=num_filters, dropout=dropout)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # === 计算类别权重 ===
        class_counts = y_train.value_counts().sort_index().values
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum()  # 可选：归一化
        weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        # === 加权损失函数 ===
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val.values, dtype=torch.long)), batch_size=32)

        model.train()
        for epoch in range(10):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                preds = outputs.argmax(1)
                y_pred.extend(preds.cpu().numpy())
                y_true.extend(labels.cpu().numpy())
        return f1_score(y_true, y_pred, average='macro')

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    best_params = study.best_params
    print("[Best CNN Params]", best_params)

    # === 用最优参数重新训练并输出评估 ===
    model = TextCNN(embed_dim=X_train.shape[1], num_classes=num_classes,
                    num_filters=best_params["num_filters"], dropout=best_params["dropout"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 再次计算权重（不应包含验证集）
    class_counts = y_train.value_counts().sort_index().values
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                            torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                          torch.tensor(y_val.values, dtype=torch.long)), batch_size=32)
    model.train()
    for epoch in range(10):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(1)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    print("[CNN Classification Report]\n", classification_report(y_true, y_pred))
    print("[CNN Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    print("[CNN Test F1 Score]", round(f1_score(y_true, y_pred, average='macro'), 4))

    return best_params
def train_tuned_cnn(X_train, y_train, X_val, y_val, num_classes=3):
    set_seed(42)
    def objective(trial):
        num_filters = trial.suggest_categorical("num_filters", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.3, 0.7)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = TextCNN(embed_dim=X_train.shape[1], num_classes=num_classes, num_filters=num_filters, dropout=dropout)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # === 确保类别索引完整 ===
        all_classes = np.arange(num_classes)
        class_counts = np.bincount(y_train.values, minlength=num_classes)
        class_weights = 1.0 / (class_counts + 1e-6)  # 避免除零
        class_weights = class_weights / class_weights.sum()
        weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        # === 加权损失函数 ===
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val.values, dtype=torch.long)), batch_size=32)

        model.train()
        for epoch in range(10):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                preds = outputs.argmax(1)
                y_pred.extend(preds.cpu().numpy())
                y_true.extend(labels.cpu().numpy())
        return f1_score(y_true, y_pred, average='macro')

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    best_params = study.best_params
    print("[Best CNN Params]", best_params)

    # === 用最优参数重新训练并输出评估 ===
    model = TextCNN(embed_dim=X_train.shape[1], num_classes=num_classes,
                    num_filters=best_params["num_filters"], dropout=best_params["dropout"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 再次计算权重（不应包含验证集）
    all_classes = np.arange(num_classes)
    class_counts = np.bincount(y_train.values, minlength=num_classes)
    class_weights = 1.0 / (class_counts + 1e-6)  # 避免除零
    class_weights = class_weights / class_weights.sum()
    weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                            torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                          torch.tensor(y_val.values, dtype=torch.long)), batch_size=32)
    model.train()
    for epoch in range(10):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(1)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    print("[CNN Classification Report]\n", classification_report(y_true, y_pred))
    print("[CNN Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    print("[CNN Test F1 Score]", round(f1_score(y_true, y_pred, average='macro'), 4))

    return best_params, model  # 确保返回两个值

def train_tuned_lstm(X_train, y_train, X_val, y_val, num_classes=3):
    set_seed(42)
    # 确保输入为训练集和测试集，而非自动分割
    X_train = np.expand_dims(X_train, axis=1)
    X_test = np.expand_dims(X_test, axis=1)
    
    def objective(trial):
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.3, 0.7)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = TextLSTM(embed_dim=X_train.shape[-1], hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val.values, dtype=torch.long)), batch_size=32)

        model.train()
        for epoch in range(10):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                preds = outputs.argmax(1)
                y_pred.extend(preds.cpu().numpy())
                y_true.extend(labels.cpu().numpy())
        return f1_score(y_true, y_pred, average='macro')

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    best_params = study.best_params
    print("[Best LSTM Params]", best_params)

    model = TextLSTM(embed_dim=X_train.shape[-1], hidden_dim=best_params["hidden_dim"], num_classes=num_classes, dropout=best_params["dropout"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])

    full_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)), batch_size=32, shuffle=True)
    model.train()
    for epoch in range(10):
        for inputs, labels in full_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    return best_params, model

def run_cnn_with_test(X, y, num_classes=3):
    set_seed(42)
    X = np.expand_dims(X, axis=1)
    X = np.transpose(X, (0, 2, 1))
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

    best_params, model = train_tuned_cnn(X_train, y_train, X_val, y_val, num_classes)
    evaluate_model(model, X_test, y_test, model_name="CNN")
    return model  # 返回训练好的模型
    
def run_lstm_with_test1(X, y, num_classes=3):
    set_seed(42)
    X = np.expand_dims(X, axis=1)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

    best_params, model = train_tuned_lstm(X_train, y_train, X_val, y_val, num_classes)
    evaluate_model(model, X_test, y_test, model_name="LSTM")
    # 保存 LSTM 模型
    torch.save(model.state_dict(), 'lstm_model.pth')
    print("已保存lstm模型")
    return model  # 返回训练好的模型
def run_lstm_with_test(X, y, num_classes=3):
    set_seed(42)
    # 确保 CUDA 确定性
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    X = np.expand_dims(X, axis=1)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

    def worker_init_fn(worker_id):
        np.random.seed(42 + worker_id)

    def train_tuned_lstm(X_train, y_train, X_val, y_val, num_classes=3):
        set_seed(42)
        def objective(trial):
            hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
            dropout = trial.suggest_float("dropout", 0.3, 0.7)
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

            model = TextLSTM(embed_dim=X_train.shape[-1], hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            train_loader = DataLoader(
                TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)),
                batch_size=32,
                shuffle=True,
                worker_init_fn=worker_init_fn
            )
            val_loader = DataLoader(
                TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val.values, dtype=torch.long)),
                batch_size=32,
                worker_init_fn=worker_init_fn
            )

            model.train()
            for epoch in range(10):
                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    preds = outputs.argmax(1)
                    y_pred.extend(preds.cpu().numpy())
                    y_true.extend(labels.cpu().numpy())
            return f1_score(y_true, y_pred, average='macro')
        
        # 导入optuna库中的TPESampler采样器，TPESampler是Optuna中一种高效的超参数采样算法，
        # 它基于Tree-structured Parzen Estimator (TPE) 算法，能够根据之前的试验结果智能地选择下一组超参数，
        # 这里设置随机种子为42，保证每次运行代码时采样的超参数组合是可重复的
        sampler = optuna.samplers.TPESampler(seed=42)
        # 创建一个Optuna的研究对象，用于管理超参数优化过程。
        # direction="maximize" 表示优化的目标是最大化目标函数的值，即找到能使目标函数取得最大值的超参数组合
        # sampler=sampler 指定使用上面创建的TPESampler采样器来选择超参数
        study = optuna.create_study(direction="maximize", sampler=sampler)
        # 调用研究对象的optimize方法开始进行超参数优化。
        # objective 是一个自定义的目标函数，它接受一个trial对象作为输入，
        # 在目标函数中，会使用trial对象来建议超参数的值，并根据这些超参数训练模型并返回一个评估指标（如准确率、F1分数等）
        # n_trials=20 表示进行20次超参数试验，即会尝试20组不同的超参数组合
        study.optimize(objective, n_trials=20)
        # 从研究对象中获取最优的超参数组合，best_params 是一个字典，
        # 包含了使目标函数取得最大值的那组超参数及其对应的值
        best_params = study.best_params
        # 打印出最优的超参数组合，方便后续使用这些超参数来训练最终的模型
        print("[Best LSTM Params]", best_params)

        model = TextLSTM(embed_dim=X_train.shape[-1], hidden_dim=best_params["hidden_dim"], num_classes=num_classes, dropout=best_params["dropout"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])

        full_loader = DataLoader(
            TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.long)),
            batch_size=32,
            shuffle=True,
            worker_init_fn=worker_init_fn
        )
        model.train()
        for epoch in range(10):
            for inputs, labels in full_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        return best_params, model

    best_params, model = train_tuned_lstm(X_train, y_train, X_val, y_val, num_classes)
    evaluate_model(model, X_test, y_test, model_name="LSTM")
    return model

'''
[1] 加载并预处理数据...
[2] 加载词向量模型...
[3] 情感词典打分并生成标签...
[4] 构造TF-IDF模型...
[5] 构造三种文本向量...
[6] 使用SVM训练并评估...
普通平均词向量：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 1, 'gamma': 'scale', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.82      0.82      0.82        50
           2       0.87      0.87      0.87        67

    accuracy                           0.85       117
   macro avg       0.84      0.84      0.84       117
weighted avg       0.85      0.85      0.85       117

[SVM Test Confusion Matrix]
 [[41  9]
 [ 9 58]]
[SVM Test F1 Score] 0.8428

TF-IDF加权词向量：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 10, 'gamma': 'auto', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.73      0.90      0.80        50
           2       0.91      0.75      0.82        67

    accuracy                           0.81       117
   macro avg       0.82      0.82      0.81       117
weighted avg       0.83      0.81      0.81       117

[SVM Test Confusion Matrix]
 [[45  5]
 [17 50]]
[SVM Test F1 Score] 0.8116

融合向量（平均+最大池化）：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 10, 'gamma': 'scale', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.74      0.90      0.81        50
           2       0.91      0.76      0.83        67

    accuracy                           0.82       117
   macro avg       0.82      0.83      0.82       117
weighted avg       0.84      0.82      0.82       117

[SVM Test Confusion Matrix]
 [[45  5]
 [16 51]]
[SVM Test F1 Score] 0.8200

[7]CNN模型训练：
普通平均词向量：
[I 2025-05-02 00:14:35,586] A new study created in memory with name: no-name-b00e20c1-fe8b-46e5-8c71-bacde96a1b93
[I 2025-05-02 00:14:37,337] Trial 0 finished with value: 0.4421812349639134 and parameters: {'num_filters': 64, 'dropout': 0.43292173570499504, 'lr': 0.0012727371818312436}. Best is trial 0 with value: 0.4421812349639134.
[I 2025-05-02 00:14:38,233] Trial 1 finished with value: 0.6168478260869565 and parameters: {'num_filters': 128, 'dropout': 0.38387703302731185, 'lr': 0.00043389505192590596}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:38,842] Trial 2 finished with value: 0.4314516129032258 and parameters: {'num_filters': 64, 'dropout': 0.3864833571628292, 'lr': 0.0036119169720575106}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:39,429] Trial 3 finished with value: 0.3145833333333333 and parameters: {'num_filters': 64, 'dropout': 0.6455930150302486, 'lr': 0.0005115365365880998}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:40,034] Trial 4 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.5849959763638335, 'lr': 0.003745617118607212}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:40,633] Trial 5 finished with value: 0.33279764296236775 and parameters: {'num_filters': 64, 'dropout': 0.5883997100862295, 'lr': 0.0017821654919412749}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:42,157] Trial 6 finished with value: 0.5675544794188861 and parameters: {'num_filters': 256, 'dropout': 0.5005121709628205, 'lr': 0.0001731042225261222}. Best is trial 1 with value: 0.6168478260869565.
[I 2025-05-02 00:14:43,045] Trial 7 finished with value: 0.6179305539426315 and parameters: {'num_filters': 128, 'dropout': 0.6409056663478151, 'lr': 0.0031688821173369375}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:43,629] Trial 8 finished with value: 0.517948717948718 and parameters: {'num_filters': 64, 'dropout': 0.5213864077419941, 'lr': 0.002365950228208337}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:44,237] Trial 9 finished with value: 0.4421812349639134 and parameters: {'num_filters': 64, 'dropout': 0.6747517435968544, 'lr': 0.0010452631555212563}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:45,182] Trial 10 finished with value: 0.527085527085527 and parameters: {'num_filters': 128, 'dropout': 0.31689392585795695, 'lr': 0.00011004141402681553}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:46,076] Trial 11 finished with value: 0.5361842105263158 and parameters: {'num_filters': 128, 'dropout': 0.4152992707948469, 'lr': 0.00045984551943049093}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:46,951] Trial 12 finished with value: 0.6010610079575597 and parameters: {'num_filters': 128, 'dropout': 0.3070010813111016, 'lr': 0.00034092874814052625}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:47,837] Trial 13 finished with value: 0.5742654743932181 and parameters: {'num_filters': 128, 'dropout': 0.5730421861777547, 'lr': 0.0003003007747558497}. Best is trial 7 with value: 0.6179305539426315.
[I 2025-05-02 00:14:48,732] Trial 14 finished with value: 0.7041162227602906 and parameters: {'num_filters': 128, 'dropout': 0.4466464420913099, 'lr': 0.0008381433241064708}. Best is trial 14 with value: 0.7041162227602906.
[I 2025-05-02 00:14:50,263] Trial 15 finished with value: 0.5829397452411622 and parameters: {'num_filters': 256, 'dropout': 0.4640456517291641, 'lr': 0.0007680471762231543}. Best is trial 14 with value: 0.7041162227602906.
[I 2025-05-02 00:14:51,161] Trial 16 finished with value: 0.3691275167785235 and parameters: {'num_filters': 128, 'dropout': 0.5264507484597231, 'lr': 0.0048779813528242195}. Best is trial 14 with value: 0.7041162227602906.
[I 2025-05-02 00:14:52,052] Trial 17 finished with value: 0.3691275167785235 and parameters: {'num_filters': 128, 'dropout': 0.648622609024426, 'lr': 0.0018496759508376173}. Best is trial 14 with value: 0.7041162227602906.
[I 2025-05-02 00:14:52,957] Trial 18 finished with value: 0.41748206131767773 and parameters: {'num_filters': 128, 'dropout': 0.45512423413761716, 'lr': 0.0008508816690612609}. Best is trial 14 with value: 0.7041162227602906.
[I 2025-05-02 00:14:54,505] Trial 19 finished with value: 0.2932330827067669 and parameters: {'num_filters': 256, 'dropout': 0.5547212366440545, 'lr': 0.002169489558893197}. Best is trial 14 with value: 0.7041162227602906.
[Best CNN Params] {'num_filters': 128, 'dropout': 0.4466464420913099, 'lr': 0.0008381433241064708}
[CNN Classification Report]
               precision    recall  f1-score   support

           0       0.49      0.92      0.64        39
           2       0.86      0.33      0.47        55

    accuracy                           0.57        94
   macro avg       0.68      0.63      0.56        94
weighted avg       0.71      0.57      0.54        94

[CNN Confusion Matrix]
 [[36  3]
 [37 18]]
[CNN Test F1 Score] 0.5583
Traceback (most recent call last):
  File "d:\文本挖掘\大作业\module_code\main.py", line 101, in <module>
    main_pipeline(
  File "d:\文本挖掘\大作业\module_code\main.py", line 59, in main_pipeline
    run_cnn_with_test(X_avg, y, num_classes=3)
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "d:\文本挖掘\大作业\module_code\models1.py", line 359, in run_cnn_with_test
    best_params, model = train_tuned_cnn(X_train, y_train, X_val, y_val, num_classes)
    ^^^^^^^^^^^^^^^^^^
ValueError: too many values to unpack (expected 2)
PS D:\文本挖掘> & "D:/Program Files/Python311/python.exe" d:/文本挖掘/大作业/module_code/main.py
[1] 加载并预处理数据...
[2] 加载词向量模型...
[3] 情感词典打分并生成标签...
[4] 构造TF-IDF模型...
[5] 构造三种文本向量...
[6] 使用SVM训练并评估...
普通平均词向量：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 1, 'gamma': 'scale', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.82      0.82      0.82        50
           2       0.87      0.87      0.87        67

    accuracy                           0.85       117
   macro avg       0.84      0.84      0.84       117
weighted avg       0.85      0.85      0.85       117

[SVM Test Confusion Matrix]
 [[41  9]
 [ 9 58]]
[SVM Test F1 Score] 0.8428

TF-IDF加权词向量：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 10, 'gamma': 'auto', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.73      0.90      0.80        50
           2       0.91      0.75      0.82        67

    accuracy                           0.81       117
   macro avg       0.82      0.82      0.81       117
weighted avg       0.83      0.81      0.81       117

[SVM Test Confusion Matrix]
 [[45  5]
 [17 50]]
[SVM Test F1 Score] 0.8116

融合向量（平均+最大池化）：
Fitting 3 folds for each of 12 candidates, totalling 36 fits
[Best Params] {'C': 10, 'gamma': 'scale', 'kernel': 'rbf'}
[SVM Test Classification Report]
               precision    recall  f1-score   support

           0       0.74      0.90      0.81        50
           2       0.91      0.76      0.83        67

    accuracy                           0.82       117
   macro avg       0.82      0.83      0.82       117
weighted avg       0.84      0.82      0.82       117

[SVM Test Confusion Matrix]
 [[45  5]
 [16 51]]
[SVM Test F1 Score] 0.8200

[7]CNN模型训练：
普通平均词向量：
[I 2025-05-02 00:21:14,018] A new study created in memory with name: no-name-4583da36-1b6e-4dd3-9726-b401be62b515
[I 2025-05-02 00:21:16,108] Trial 0 finished with value: 0.2932330827067669 and parameters: {'num_filters': 128, 'dropout': 0.45486071029455505, 'lr': 0.0003523211052730151}. Best is trial 0 with value: 0.2932330827067669.
[I 2025-05-02 00:21:16,985] Trial 1 finished with value: 0.4884353741496599 and parameters: {'num_filters': 128, 'dropout': 0.6871179034758468, 'lr': 0.00013272459134818597}. Best is trial 1 with value: 0.4884353741496599.
[I 2025-05-02 00:21:17,599] Trial 2 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.5966446311178732, 'lr': 0.004481485677198593}. Best is trial 1 with value: 0.4884353741496599.
[I 2025-05-02 00:21:18,195] Trial 3 finished with value: 0.517948717948718 and parameters: {'num_filters': 64, 'dropout': 0.64473476094322, 'lr': 0.0006967519955555516}. Best is trial 3 with value: 0.517948717948718.
[I 2025-05-02 00:21:19,076] Trial 4 finished with value: 0.7112135176651306 and parameters: {'num_filters': 128, 'dropout': 0.5658046602155999, 'lr': 0.0034199227686836065}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:19,701] Trial 5 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.3090849461407625, 'lr': 0.0012836112289688526}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:21,239] Trial 6 finished with value: 0.5134224148308655 and parameters: {'num_filters': 256, 'dropout': 0.6906451304555585, 'lr': 0.0005630153423543738}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:21,848] Trial 7 finished with value: 0.3966216216216216 and parameters: {'num_filters': 64, 'dropout': 0.5055462427924293, 'lr': 0.002930144145823056}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:22,561] Trial 8 finished with value: 0.6570907432740538 and parameters: {'num_filters': 64, 'dropout': 0.5541294702571173, 'lr': 0.0002157703034334175}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:24,081] Trial 9 finished with value: 0.4151111111111111 and parameters: {'num_filters': 256, 'dropout': 0.5768397666330497, 'lr': 0.004425006866158129}. Best is trial 4 with value: 0.7112135176651306.
[I 2025-05-02 00:21:24,975] Trial 10 finished with value: 0.7446808510638298 and parameters: {'num_filters': 128, 'dropout': 0.3964830272433064, 'lr': 0.001683797751597935}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:25,862] Trial 11 finished with value: 0.4054472699109333 and parameters: {'num_filters': 128, 'dropout': 0.39391737340013616, 'lr': 0.0017589218726906056}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:26,757] Trial 12 finished with value: 0.3691275167785235 and parameters: {'num_filters': 128, 'dropout': 0.4144506456910304, 'lr': 0.0015200895843283154}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:27,637] Trial 13 finished with value: 0.3691275167785235 and parameters: {'num_filters': 128, 'dropout': 0.3215037409636879, 'lr': 0.0023333720979834744}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:28,530] Trial 14 finished with value: 0.6368181818181818 and parameters: {'num_filters': 128, 'dropout': 0.5010288539373358, 'lr': 0.0010497812010233107}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:29,427] Trial 15 finished with value: 0.5498084291187739 and parameters: {'num_filters': 128, 'dropout': 0.39781263426201346, 'lr': 0.0026363669419191015}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:30,325] Trial 16 finished with value: 0.6481218536207565 and parameters: {'num_filters': 128, 'dropout': 0.45461270258375197, 'lr': 0.0009103412556881221}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:31,844] Trial 17 finished with value: 0.4782286912544714 and parameters: {'num_filters': 256, 'dropout': 0.5489276423041551, 'lr': 0.0032537308332377534}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:32,742] Trial 18 finished with value: 0.6016404647983595 and parameters: {'num_filters': 128, 'dropout': 0.35949922635914566, 'lr': 0.0019826480541429857}. Best is trial 10 with value: 0.7446808510638298.
[I 2025-05-02 00:21:33,642] Trial 19 finished with value: 0.4474046278924328 and parameters: {'num_filters': 128, 'dropout': 0.45698447940826964, 'lr': 0.00046866843928844123}. Best is trial 10 with value: 0.7446808510638298.
[Best CNN Params] {'num_filters': 128, 'dropout': 0.3964830272433064, 'lr': 0.001683797751597935}
[CNN Classification Report]
               precision    recall  f1-score   support

           0       0.42      1.00      0.59        39
           2       1.00      0.02      0.04        55

    accuracy                           0.43        94
   macro avg       0.71      0.51      0.31        94
weighted avg       0.76      0.43      0.27        94

[CNN Confusion Matrix]
 [[39  0]
 [54  1]]
[CNN Test F1 Score] 0.3133
[CNN Test Classification Report]
               precision    recall  f1-score   support

           0       0.44      1.00      0.61        50
           2       1.00      0.04      0.09        67

    accuracy                           0.45       117
   macro avg       0.72      0.52      0.35       117
weighted avg       0.76      0.45      0.31       117

[CNN Test Confusion Matrix]
 [[50  0]
 [64  3]]
[CNN Test F1 Score] 0.3477

TF-IDF加权词向量：
[I 2025-05-02 00:21:34,552] A new study created in memory with name: no-name-24aefa60-7726-4827-a8d8-6da70d566332
[I 2025-05-02 00:21:35,438] Trial 0 finished with value: 0.3929458519622454 and parameters: {'num_filters': 128, 'dropout': 0.6576174245907187, 'lr': 0.0003158684777980759}. Best is trial 0 with value: 0.3929458519622454.
[I 2025-05-02 00:21:36,962] Trial 1 finished with value: 0.6063384267119412 and parameters: {'num_filters': 256, 'dropout': 0.507345044486124, 'lr': 0.0001037377326043587}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:37,541] Trial 2 finished with value: 0.326790450928382 and parameters: {'num_filters': 64, 'dropout': 0.6442078354396992, 'lr': 0.0022695228156155937}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:39,087] Trial 3 finished with value: 0.43184901936598 and parameters: {'num_filters': 256, 'dropout': 0.5542226674923618, 'lr': 0.00019821138612259224}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:40,616] Trial 4 finished with value: 0.40776209677419356 and parameters: {'num_filters': 256, 'dropout': 0.5014527063655552, 'lr': 0.00037325372719015064}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:41,514] Trial 5 finished with value: 0.48193508879363134 and parameters: {'num_filters': 128, 'dropout': 0.5907674020259626, 'lr': 0.0033216252195324507}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:42,407] Trial 6 finished with value: 0.527085527085527 and parameters: {'num_filters': 128, 'dropout': 0.6310055392659395, 'lr': 0.003361043181166134}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:42,991] Trial 7 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.5143420938887299, 'lr': 0.0014773454354097778}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:43,600] Trial 8 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.3874350553273018, 'lr': 0.0049546278041419185}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:45,191] Trial 9 finished with value: 0.3966216216216216 and parameters: {'num_filters': 256, 'dropout': 0.5387938908905223, 'lr': 0.0011865996164900517}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:46,744] Trial 10 finished with value: 0.6009179575444636 and parameters: {'num_filters': 256, 'dropout': 0.3963673191688931, 'lr': 0.00014118200581521515}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:48,282] Trial 11 finished with value: 0.3326448947979863 and parameters: {'num_filters': 256, 'dropout': 0.40519017375310246, 'lr': 0.00010182988258743879}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:49,857] Trial 12 finished with value: 0.5185229303156641 and parameters: {'num_filters': 256, 'dropout': 0.3118500629769143, 'lr': 0.00010153047292008952}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:51,415] Trial 13 finished with value: 0.43726053639846746 and parameters: {'num_filters': 256, 'dropout': 0.4151040345797724, 'lr': 0.00019320611676820713}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:52,974] Trial 14 finished with value: 0.3691275167785235 and parameters: {'num_filters': 256, 'dropout': 0.4510543126757877, 'lr': 0.0005964524153601214}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:54,547] Trial 15 finished with value: 0.5498084291187739 and parameters: {'num_filters': 256, 'dropout': 0.32538659326272806, 'lr': 0.00017601200943622185}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:56,113] Trial 16 finished with value: 0.49858131880603795 and parameters: {'num_filters': 256, 'dropout': 0.45696055099027894, 'lr': 0.00032645567423208235}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:57,677] Trial 17 finished with value: 0.4036654135338346 and parameters: {'num_filters': 256, 'dropout': 0.3557894832880466, 'lr': 0.0001367094934306583}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:58,268] Trial 18 finished with value: 0.3133116883116883 and parameters: {'num_filters': 64, 'dropout': 0.46477942584041143, 'lr': 0.0005914463347329064}. Best is trial 1 with value: 0.6063384267119412.
[I 2025-05-02 00:21:59,176] Trial 19 finished with value: 0.47870206489675515 and parameters: {'num_filters': 128, 'dropout': 0.5944496273077843, 'lr': 0.00024702313800856846}. Best is trial 1 with value: 0.6063384267119412.
[Best CNN Params] {'num_filters': 256, 'dropout': 0.507345044486124, 'lr': 0.0001037377326043587}
[CNN Classification Report]
               precision    recall  f1-score   support

           0       0.46      0.28      0.35        39
           2       0.60      0.76      0.67        55

    accuracy                           0.56        94
   macro avg       0.53      0.52      0.51        94
weighted avg       0.54      0.56      0.54        94

[CNN Confusion Matrix]
 [[11 28]
 [13 42]]
[CNN Test F1 Score] 0.5106
[CNN Test Classification Report]
               precision    recall  f1-score   support

           0       0.38      0.26      0.31        50
           2       0.55      0.69      0.61        67

    accuracy                           0.50       117
   macro avg       0.47      0.47      0.46       117
weighted avg       0.48      0.50      0.48       117

[CNN Test Confusion Matrix]
 [[13 37]
 [21 46]]
[CNN Test F1 Score] 0.4614

融合向量（平均+最大池化）：
[I 2025-05-02 00:22:00,768] A new study created in memory with name: no-name-0d734a08-8b98-4458-9c53-ced7342343a5
[I 2025-05-02 00:22:01,605] Trial 0 finished with value: 0.47517730496453897 and parameters: {'num_filters': 64, 'dropout': 0.4113682426490757, 'lr': 0.0025031754915098422}. Best is trial 0 with value: 0.47517730496453897.
[I 2025-05-02 00:22:02,431] Trial 1 finished with value: 0.5265567765567765 and parameters: {'num_filters': 64, 'dropout': 0.6540412971097818, 'lr': 0.0003252841291992689}. Best is trial 1 with value: 0.5265567765567765.
[I 2025-05-02 00:22:05,379] Trial 2 finished with value: 0.3691275167785235 and parameters: {'num_filters': 256, 'dropout': 0.5041623697526578, 'lr': 0.0005461251693657046}. Best is trial 1 with value: 0.5265567765567765.
[I 2025-05-02 00:22:08,423] Trial 3 finished with value: 0.616326530612245 and parameters: {'num_filters': 256, 'dropout': 0.6937363846491542, 'lr': 0.0029223964981005893}. Best is trial 3 with value: 0.616326530612245.
[I 2025-05-02 00:22:11,453] Trial 4 finished with value: 0.3691275167785235 and parameters: {'num_filters': 256, 'dropout': 0.34118305402924043, 'lr': 0.00311646935937848}. Best is trial 3 with value: 0.616326530612245.
[I 2025-05-02 00:22:12,883] Trial 5 finished with value: 0.46510277551968415 and parameters: {'num_filters': 128, 'dropout': 0.637927336551402, 'lr': 0.00023361005870037023}. Best is trial 3 with value: 0.616326530612245.
[I 2025-05-02 00:22:13,706] Trial 6 finished with value: 0.4361063950198076 and parameters: {'num_filters': 64, 'dropout': 0.5810943254171868, 'lr': 0.00023948403981286634}. Best is trial 3 with value: 0.616326530612245.
[I 2025-05-02 00:22:16,638] Trial 7 finished with value: 0.4731373889268626 and parameters: {'num_filters': 256, 'dropout': 0.6722083527249526, 'lr': 0.0002164562806171183}. Best is trial 3 with value: 0.616326530612245.
[I 2025-05-02 00:22:18,074] Trial 8 finished with value: 0.6657183499288762 and parameters: {'num_filters': 128, 'dropout': 0.40927984106961923, 'lr': 0.004570657619949145}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:21,009] Trial 9 finished with value: 0.3133116883116883 and parameters: {'num_filters': 256, 'dropout': 0.6442880880570333, 'lr': 0.0033558518881012505}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:22,453] Trial 10 finished with value: 0.2932330827067669 and parameters: {'num_filters': 128, 'dropout': 0.3039080281068153, 'lr': 0.001225144137778515}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:23,987] Trial 11 finished with value: 0.4151111111111111 and parameters: {'num_filters': 128, 'dropout': 0.455855826019928, 'lr': 0.001456766782310738}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:25,446] Trial 12 finished with value: 0.35172413793103446 and parameters: {'num_filters': 128, 'dropout': 0.5423409644137217, 'lr': 0.004181567112146926}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:28,352] Trial 13 finished with value: 0.6142270861833106 and parameters: {'num_filters': 256, 'dropout': 0.3962084063287314, 'lr': 0.0018693433540617405}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:29,792] Trial 14 finished with value: 0.5050895050895051 and parameters: {'num_filters': 128, 'dropout': 0.43683557993038047, 'lr': 0.004709269354664716}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:32,889] Trial 15 finished with value: 0.37012219156484033 and parameters: {'num_filters': 256, 'dropout': 0.5793876024848277, 'lr': 0.001004683941819365}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:34,357] Trial 16 finished with value: 0.36486486486486486 and parameters: {'num_filters': 128, 'dropout': 0.3665959454418926, 'lr': 0.0007150868427264488}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:35,809] Trial 17 finished with value: 0.4930579460699943 and parameters: {'num_filters': 128, 'dropout': 0.4764402932408855, 'lr': 0.00012922045244407647}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:38,905] Trial 18 finished with value: 0.6224899598393574 and parameters: {'num_filters': 256, 'dropout': 0.6979748689188271, 'lr': 0.0021531983337984145}. Best is trial 8 with value: 0.6657183499288762.
[I 2025-05-02 00:22:39,845] Trial 19 finished with value: 0.3691275167785235 and parameters: {'num_filters': 64, 'dropout': 0.5153124733676485, 'lr': 0.0022132849834868564}. Best is trial 8 with value: 0.6657183499288762.
[Best CNN Params] {'num_filters': 128, 'dropout': 0.40927984106961923, 'lr': 0.004570657619949145}
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
[CNN Classification Report]
               precision    recall  f1-score   support

           0       0.41      1.00      0.59        39
           2       0.00      0.00      0.00        55

    accuracy                           0.41        94
   macro avg       0.21      0.50      0.29        94
weighted avg       0.17      0.41      0.24        94

[CNN Confusion Matrix]
 [[39  0]
 [55  0]]
[CNN Test F1 Score] 0.2932
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
D:\Program Files\Python311\Lib\site-packages\sklearn\metrics\_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
[CNN Test Classification Report]
               precision    recall  f1-score   support

           0       0.43      1.00      0.60        50
           2       0.00      0.00      0.00        67

    accuracy                           0.43       117
   macro avg       0.21      0.50      0.30       117
weighted avg       0.18      0.43      0.26       117

[CNN Test Confusion Matrix]
 [[50  0]
 [67  0]]
[CNN Test F1 Score] 0.2994

[8]LSTM模型训练：
普通平均词向量：
[I 2025-05-02 00:22:41,446] A new study created in memory with name: no-name-036eda14-cc79-42a7-9663-0dc0487887ec
[I 2025-05-02 00:22:42,571] Trial 0 finished with value: 0.8895676691729324 and parameters: {'hidden_dim': 256, 'dropout': 0.5516255619384558, 'lr': 0.0038500879368497496}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:43,196] Trial 1 finished with value: 0.855811209439528 and parameters: {'hidden_dim': 64, 'dropout': 0.3348565461525725, 'lr': 0.0003918033910237647}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:43,941] Trial 2 finished with value: 0.8674812030075187 and parameters: {'hidden_dim': 128, 'dropout': 0.38210982346428723, 'lr': 0.000294613724980453}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:44,600] Trial 3 finished with value: 0.7257294429708223 and parameters: {'hidden_dim': 64, 'dropout': 0.6598343417335072, 'lr': 0.00015663258825316116}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:45,652] Trial 4 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 256, 'dropout': 0.49459988577031067, 'lr': 0.0005308568454759847}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:46,255] Trial 5 finished with value: 0.8493589743589745 and parameters: {'hidden_dim': 64, 'dropout': 0.487967504019332, 'lr': 0.0027375110465198164}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:46,983] Trial 6 finished with value: 0.8674812030075187 and parameters: {'hidden_dim': 128, 'dropout': 0.5906467716055819, 'lr': 0.0003491266213993125}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:47,570] Trial 7 finished with value: 0.8544371649791542 and parameters: {'hidden_dim': 64, 'dropout': 0.3916567048376957, 'lr': 0.00047078210271544796}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:48,153] Trial 8 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 64, 'dropout': 0.37496691542186444, 'lr': 0.004572329122761718}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:48,737] Trial 9 finished with value: 0.879021879021879 and parameters: {'hidden_dim': 64, 'dropout': 0.3826220612371727, 'lr': 0.0005673546851678649}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:49,819] Trial 10 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 256, 'dropout': 0.5843363438962279, 'lr': 0.0012118920821738096}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:50,871] Trial 11 finished with value: 0.8649425287356323 and parameters: {'hidden_dim': 256, 'dropout': 0.493472266006078, 'lr': 0.001087126049197403}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:51,916] Trial 12 finished with value: 0.8504545454545455 and parameters: {'hidden_dim': 256, 'dropout': 0.5527175796110516, 'lr': 0.0018743940984030634}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:52,968] Trial 13 finished with value: 0.805383022774327 and parameters: {'hidden_dim': 256, 'dropout': 0.47292703791280066, 'lr': 0.00010271753665179569}. Best is trial 0 with value: 0.8895676691729324.
[I 2025-05-02 00:22:54,025] Trial 14 finished with value: 0.8981581798483207 and parameters: {'hidden_dim': 256, 'dropout': 0.6904848501726233, 'lr': 0.004594246672038747}. Best is trial 14 with value: 0.8981581798483207.
[I 2025-05-02 00:22:55,089] Trial 15 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 256, 'dropout': 0.684178158322055, 'lr': 0.004959564151682301}. Best is trial 14 with value: 0.8981581798483207.
[I 2025-05-02 00:22:56,186] Trial 16 finished with value: 0.8755266642590587 and parameters: {'hidden_dim': 256, 'dropout': 0.6309558683160189, 'lr': 0.0025042872464880414}. Best is trial 14 with value: 0.8981581798483207.
[I 2025-05-02 00:22:57,256] Trial 17 finished with value: 0.8904428904428905 and parameters: {'hidden_dim': 256, 'dropout': 0.5378630299633569, 'lr': 0.0031304541944618736}. Best is trial 14 with value: 0.8981581798483207.
[I 2025-05-02 00:22:58,030] Trial 18 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 128, 'dropout': 0.689410148200801, 'lr': 0.0012983884322422532}. Best is trial 14 with value: 0.8981581798483207.
[I 2025-05-02 00:22:59,101] Trial 19 finished with value: 0.8290909090909091 and parameters: {'hidden_dim': 256, 'dropout': 0.43666343326443396, 'lr': 0.0026135723181048617}. Best is trial 14 with value: 0.8981581798483207.
[Best LSTM Params] {'hidden_dim': 256, 'dropout': 0.6904848501726233, 'lr': 0.004594246672038747}
[LSTM Test Classification Report]
               precision    recall  f1-score   support

           0       0.85      0.90      0.87        50
           2       0.92      0.88      0.90        67

    accuracy                           0.89       117
   macro avg       0.89      0.89      0.89       117
weighted avg       0.89      0.89      0.89       117

[LSTM Test Confusion Matrix]
 [[45  5]
 [ 8 59]]
[LSTM Test F1 Score] 0.8873
/nTF-IDF加权词向量：
[I 2025-05-02 00:23:00,175] A new study created in memory with name: no-name-68a03a7f-2334-4157-986e-ad4e26ba142e
[I 2025-05-02 00:23:01,230] Trial 0 finished with value: 0.8199233716475096 and parameters: {'hidden_dim': 256, 'dropout': 0.5066472049620733, 'lr': 0.00042501214509159114}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:02,281] Trial 1 finished with value: 0.7631048387096775 and parameters: {'hidden_dim': 256, 'dropout': 0.5345287039568765, 'lr': 0.00013408940612411076}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:02,854] Trial 2 finished with value: 0.7696078431372549 and parameters: {'hidden_dim': 64, 'dropout': 0.6578326109636138, 'lr': 0.0030215280121878643}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:03,902] Trial 3 finished with value: 0.8076321174912724 and parameters: {'hidden_dim': 256, 'dropout': 0.433049314830677, 'lr': 0.0005627203761204228}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:04,503] Trial 4 finished with value: 0.49642857142857144 and parameters: {'hidden_dim': 64, 'dropout': 0.35965493355692985, 'lr': 0.0001380347392063995}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:05,080] Trial 5 finished with value: 0.7771455666192508 and parameters: {'hidden_dim': 64, 'dropout': 0.37701832574165867, 'lr': 0.000641333645095134}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:05,826] Trial 6 finished with value: 0.7892625368731563 and parameters: {'hidden_dim': 128, 'dropout': 0.5273817372613343, 'lr': 0.00039620300435906923}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:06,421] Trial 7 finished with value: 0.7771455666192508 and parameters: {'hidden_dim': 64, 'dropout': 0.39373398966402334, 'lr': 0.0008900057554265655}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:07,005] Trial 8 finished with value: 0.5640579710144927 and parameters: {'hidden_dim': 64, 'dropout': 0.6158655532651462, 'lr': 0.00010423734261984627}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:08,135] Trial 9 finished with value: 0.7791353383458646 and parameters: {'hidden_dim': 256, 'dropout': 0.6278321443219342, 'lr': 0.0004090635184293631}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:08,897] Trial 10 finished with value: 0.8076321174912724 and parameters: {'hidden_dim': 128, 'dropout': 0.4795367747873437, 'lr': 0.0020464505686480284}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:09,991] Trial 11 finished with value: 0.7951573849878935 and parameters: {'hidden_dim': 256, 'dropout': 0.45936576426890513, 'lr': 0.0011062850646883227}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:11,065] Trial 12 finished with value: 0.7771455666192508 and parameters: {'hidden_dim': 256, 'dropout': 0.43716325662523026, 'lr': 0.00028919574049360807}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:12,144] Trial 13 finished with value: 0.7926470588235295 and parameters: {'hidden_dim': 256, 'dropout': 0.5674073430755293, 'lr': 0.00021693877055043017}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:13,237] Trial 14 finished with value: 0.8076321174912724 and parameters: {'hidden_dim': 256, 'dropout': 0.3130480653741565, 'lr': 0.0005851460032723671}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:14,362] Trial 15 finished with value: 0.7972988310066962 and parameters: {'hidden_dim': 256, 'dropout': 0.42853858721129023, 'lr': 0.0015131619289834696}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:15,140] Trial 16 finished with value: 0.7868480725623583 and parameters: {'hidden_dim': 128, 'dropout': 0.5041259416055341, 'lr': 0.0044581963406042915}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:16,183] Trial 17 finished with value: 0.7951573849878935 and parameters: {'hidden_dim': 256, 'dropout': 0.5756909611581291, 'lr': 0.00021897396276778947}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:17,248] Trial 18 finished with value: 0.8076321174912724 and parameters: {'hidden_dim': 256, 'dropout': 0.32376957262819805, 'lr': 0.00043719481156660186}. Best is trial 0 with value: 0.8199233716475096.
[I 2025-05-02 00:23:18,329] Trial 19 finished with value: 0.855811209439528 and parameters: {'hidden_dim': 256, 'dropout': 0.41428115716312663, 'lr': 0.0009917679555935842}. Best is trial 19 with value: 0.855811209439528.
[Best LSTM Params] {'hidden_dim': 256, 'dropout': 0.41428115716312663, 'lr': 0.0009917679555935842}
[LSTM Test Classification Report]
               precision    recall  f1-score   support

           0       0.79      0.84      0.82        50
           2       0.88      0.84      0.85        67

    accuracy                           0.84       117
   macro avg       0.83      0.84      0.84       117
weighted avg       0.84      0.84      0.84       117

[LSTM Test Confusion Matrix]
 [[42  8]
 [11 56]]
[LSTM Test F1 Score] 0.8352
/n融合向量（平均+最大池化）：
[I 2025-05-02 00:23:19,363] A new study created in memory with name: no-name-9b2a1f21-6cac-4b15-8f26-1d64bf147f46
[I 2025-05-02 00:23:20,247] Trial 0 finished with value: 0.7653396399947444 and parameters: {'hidden_dim': 128, 'dropout': 0.6238617620019938, 'lr': 0.002267782658189127}. Best is trial 0 with value: 0.7653396399947444.
[I 2025-05-02 00:23:21,020] Trial 1 finished with value: 0.810483870967742 and parameters: {'hidden_dim': 128, 'dropout': 0.3183312541669193, 'lr': 0.0040491093571597666}. Best is trial 1 with value: 0.810483870967742.
[I 2025-05-02 00:23:22,265] Trial 2 finished with value: 0.7937266038466504 and parameters: {'hidden_dim': 256, 'dropout': 0.5036167782690618, 'lr': 0.00013415197968370758}. Best is trial 1 with value: 0.810483870967742.
[I 2025-05-02 00:23:23,079] Trial 3 finished with value: 0.8649425287356323 and parameters: {'hidden_dim': 128, 'dropout': 0.3202782140634813, 'lr': 0.00028194205678668314}. Best is trial 3 with value: 0.8649425287356323.
[I 2025-05-02 00:23:24,379] Trial 4 finished with value: 0.9123543123543123 and parameters: {'hidden_dim': 256, 'dropout': 0.35126037620516615, 'lr': 0.000270791973914981}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:25,584] Trial 5 finished with value: 0.8813539873780838 and parameters: {'hidden_dim': 256, 'dropout': 0.47768272093009323, 'lr': 0.0005448520486860346}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:26,873] Trial 6 finished with value: 0.8806968962732202 and parameters: {'hidden_dim': 256, 'dropout': 0.6762850976368517, 'lr': 0.00025979939837861553}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:28,125] Trial 7 finished with value: 0.8918545789231478 and parameters: {'hidden_dim': 256, 'dropout': 0.47888563332398437, 'lr': 0.0031953846505204477}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:29,417] Trial 8 finished with value: 0.836562344759066 and parameters: {'hidden_dim': 256, 'dropout': 0.6011970066601215, 'lr': 0.0008599057317120157}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:30,711] Trial 9 finished with value: 0.7976662512744987 and parameters: {'hidden_dim': 256, 'dropout': 0.5405352770381404, 'lr': 0.00019553159121386658}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:31,364] Trial 10 finished with value: 0.9023883696780892 and parameters: {'hidden_dim': 64, 'dropout': 0.3823150356168389, 'lr': 0.0009945490440992494}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:31,979] Trial 11 finished with value: 0.8755266642590587 and parameters: {'hidden_dim': 64, 'dropout': 0.3846974172299492, 'lr': 0.0012704557688507023}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:32,606] Trial 12 finished with value: 0.8895676691729324 and parameters: {'hidden_dim': 64, 'dropout': 0.40547468004277465, 'lr': 0.000459321564202964}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:33,254] Trial 13 finished with value: 0.8885727833096254 and parameters: {'hidden_dim': 64, 'dropout': 0.39835157607702304, 'lr': 0.001014870902922637}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:33,876] Trial 14 finished with value: 0.8813539873780838 and parameters: {'hidden_dim': 64, 'dropout': 0.3614044551088812, 'lr': 0.001568630191400287}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:34,489] Trial 15 finished with value: 0.8179176755447942 and parameters: {'hidden_dim': 64, 'dropout': 0.4358947831487999, 'lr': 0.00042141201774152474}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:35,123] Trial 16 finished with value: 0.7631048387096775 and parameters: {'hidden_dim': 64, 'dropout': 0.34519974504446327, 'lr': 0.00013056856355017347}. Best is trial 4 with value: 0.9123543123543123.
[I 2025-05-02 00:23:35,774] Trial 17 finished with value: 0.9337406015037594 and parameters: {'hidden_dim': 64, 'dropout': 0.42891733580457675, 'lr': 0.0006429494402859698}. Best is trial 17 with value: 0.9337406015037594.
[I 2025-05-02 00:23:36,997] Trial 18 finished with value: 0.8755266642590587 and parameters: {'hidden_dim': 256, 'dropout': 0.4347269223497704, 'lr': 0.0006357461754468505}. Best is trial 17 with value: 0.9337406015037594.
[I 2025-05-02 00:23:37,812] Trial 19 finished with value: 0.8511752527097796 and parameters: {'hidden_dim': 128, 'dropout': 0.5395319795685416, 'lr': 0.00031970782793300673}. Best is trial 17 with value: 0.9337406015037594.
[Best LSTM Params] {'hidden_dim': 64, 'dropout': 0.42891733580457675, 'lr': 0.0006429494402859698}
[LSTM Test Classification Report]
               precision    recall  f1-score   support

           0       0.75      0.78      0.76        50
           2       0.83      0.81      0.82        67

    accuracy                           0.79       117
   macro avg       0.79      0.79      0.79       117
weighted avg       0.80      0.79      0.80       117

[LSTM Test Confusion Matrix]
 [[39 11]
 [13 54]]
[LSTM Test F1 Score] 0.7914
'''