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


class EnhancedTextLSTM(nn.Module):
    """支持双向的LSTM模型"""

    def __init__(self,
                 embed_dim=200,
                 hidden_dim=256,  # 匹配预训练模型的单向维度
                 num_classes=3,
                 num_layers=2,
                 dropout=0.3,
                 bidirectional=True):  # 必须为True
        super().__init__()
        # 参数校验
        assert isinstance(bidirectional, bool), "bidirectional 必须是布尔值"

        # 双向参数配置
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # LSTM层定义
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional  # 关键修改
        )
        # 定义全连接层
        self.fc = nn.Linear(
            hidden_dim * 2 if bidirectional else hidden_dim,  # 双向则维度翻倍
            num_classes
        )

        # 全连接层输入维度调整
        fc_input_dim = hidden_dim * self.num_directions
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_input_dim, num_classes)

    def forward(self, x):
        # 前向传播
        lstm_out, _ = self.lstm(x)  # 输出形状: (batch, seq_len, hidden_dim * num_directions)

        # 处理双向输出
        if self.bidirectional:
            # 分别取正向和反向的最后一个时间步输出
            forward_out = lstm_out[:, -1, :self.lstm.hidden_size]
            backward_out = lstm_out[:, 0, self.lstm.hidden_size:]
            last_output = torch.cat((forward_out, backward_out), dim=1)
        else:
            last_output = lstm_out[:, -1, :]

        # 全连接层
        output = self.fc(self.dropout(last_output))
        return output


# ========== SVM 模型与参数优化 ==========
def train_tuned_svm(X, y):
    param_grid = {
        'kernel': ['linear', 'rbf'],
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto']
    }

    # 使用train_test_split提前划分数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 然后在X_train上做GridSearchCV
    grid = GridSearchCV(SVC(), param_grid, scoring='f1_macro', cv=3, verbose=1)
    grid.fit(X_train, y_train)

    # 最后在独立X_test上评估
    print("[Best Params]", grid.best_params_)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    print("[Test Classification Report]\n", classification_report(y_test, y_pred))
    print("[Test Confusion Matrix]\n", confusion_matrix(y_test, y_pred))
    print(f"[Test F1 Score] {f1_score(y_test, y_pred, average='macro'):.4f}")

    return best_model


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
class TextLSTM(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_classes, dropout=0.5):
        super(TextLSTM, self).__init__()
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


# ========== CNN 超参优化 + 训练 ==========
def train_tuned_cnn(X, y, num_classes=3):
    X = np.expand_dims(X, axis=1)
    X = np.transpose(X, (0, 2, 1))
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial):
        num_filters = trial.suggest_categorical("num_filters", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.3, 0.7)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = TextCNN(embed_dim=X.shape[1], num_classes=num_classes, num_filters=num_filters, dropout=dropout)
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
    print("[Best CNN Params]", study.best_params)

    # === 用最优参数重新训练并输出评估 ===
    best_params = study.best_params
    model = TextCNN(embed_dim=X.shape[1], num_classes=num_classes, num_filters=best_params["num_filters"], dropout=best_params["dropout"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])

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

    print("[CNN Classification Report]\n", classification_report(y_true, y_pred))
    print("[CNN Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    validation_score = f1_score(y_true, y_pred, average='macro')
    print(f"[CNN Validation F1 Score] {validation_score:.4f}")
    return best_params, validation_score


# ========== LSTM 超参优化 + 训练 ==========
def train_tuned_lstm(X, y, num_classes=3):
    X = np.expand_dims(X, axis=1)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial):
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.3, 0.7)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = TextLSTM(embed_dim=X.shape[-1], hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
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
    print("[Best LSTM Params]", study.best_params)

    # === 用最优参数重新训练并输出评估 ===
    best_params = study.best_params
    model = TextLSTM(embed_dim=X.shape[-1], hidden_dim=best_params["hidden_dim"], num_classes=num_classes, dropout=best_params["dropout"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])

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

    # 将模型设置为评估模式。在评估模式下，一些特定的层（如Dropout、BatchNorm等）会改变其行为，
    # 例如Dropout层会停止随机丢弃神经元，以保证评估结果的一致性和可重复性
    model.eval()

    # 初始化两个空列表，用于存储真实标签和预测标签
    y_true, y_pred = [], []

    # 使用torch.no_grad()上下文管理器，在该上下文内进行的所有计算都不会进行梯度计算，
    # 这可以节省内存并加快推理速度，因为在评估阶段不需要计算梯度
    with torch.no_grad():
        # 遍历验证数据加载器val_loader中的每个批次数据
        for inputs, labels in val_loader:
            # 将输入数据和对应的标签移动到指定的设备（如GPU）上进行计算
            inputs, labels = inputs.to(device), labels.to(device)
            # 将输入数据传入模型，得到模型的输出结果
            outputs = model(inputs)
            # 对模型的输出结果在维度1上取最大值的索引，得到预测的类别标签
            preds = outputs.argmax(1)
            # 将预测标签从GPU移到CPU上，并转换为NumPy数组，然后添加到y_pred列表中
            y_pred.extend(preds.cpu().numpy())
            # 将真实标签从GPU移到CPU上，并转换为NumPy数组，然后添加到y_true列表中
            y_true.extend(labels.cpu().numpy())

    # 打印LSTM模型的分类报告，使用sklearn库中的classification_report函数，
    # 该报告包含了每个类别的精确率（precision）、召回率（recall）、F1分数（f1-score）和支持度（support）等信息
    print("[LSTM Classification Report]\n", classification_report(y_true, y_pred))
    # 打印LSTM模型的混淆矩阵，使用sklearn库中的confusion_matrix函数，
    # 混淆矩阵可以直观地展示模型在每个类别上的分类情况，对角线元素表示分类正确的样本数
    print("[LSTM Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    # 计算验证集上的宏平均F1分数，使用sklearn库中的f1_score函数，
    # 宏平均F1分数是对每个类别的F1分数求平均值，不考虑类别样本数量的差异
    validation_score = f1_score(y_true, y_pred, average='macro')
    # 打印验证集上的宏平均F1分数，保留四位小数
    print(f"[LSTM Validation F1 Score] {validation_score:.4f}")
    # 返回最优的超参数组合和验证集上的宏平均F1分数
    return best_params, validation_score