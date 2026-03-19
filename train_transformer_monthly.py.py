# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 08:38:18 2026

@author: 余葵
"""

import os
temp_dir = 'C:/temp'
os.environ['TEMP'] = temp_dir
os.environ['TMP'] = temp_dir
if not os.path.exists(temp_dir):
    os.makedirs(temp_dir)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import joblib
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def model_evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R²': round(r2,4)}

def create_sequences(X, y, time_step=3):
    X_seq, y_seq = [], []
    for i in range(time_step, len(X)):
        X_seq.append(X.iloc[i-time_step:i].values)
        y_seq.append(y.iloc[i])
    return np.array(X_seq), np.array(y_seq)

X_train, y_train, X_val, y_val, X_test, y_test = joblib.load('dataset_split_monthly.pkl')
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

time_step = 3
X_train_seq, y_train_seq = create_sequences(X_train, y_train, time_step)
X_val_seq, y_val_seq = create_sequences(X_val, y_val, time_step)
X_test_seq, y_test_seq = create_sequences(X_test, y_test, time_step)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_train_t = torch.FloatTensor(X_train_seq).to(device)
y_train_t = torch.FloatTensor(y_train_seq).to(device).unsqueeze(1)
X_val_t = torch.FloatTensor(X_val_seq).to(device)
y_val_t = torch.FloatTensor(y_val_seq).to(device).unsqueeze(1)
X_test_t = torch.FloatTensor(X_test_seq).to(device)
y_test_t = torch.FloatTensor(y_test_seq).to(device).unsqueeze(1)

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_size, d_model=32, nhead=4, num_layers=2, output_size=1, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, output_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.proj(x)
        seq_len = x.size(1)
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.fc(x[:, -1, :])
        return x

input_size = X_train_seq.shape[2]
model = TimeSeriesTransformer(input_size).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)

batch_size = 4
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=False)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

best_val_loss = float('inf')
epochs = 100
for epoch in range(epochs):
    model.train()
    train_loss = 0
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * Xb.size(0)
    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            pred = model(Xb)
            loss = criterion(pred, yb)
            val_loss += loss.item() * Xb.size(0)
    val_loss /= len(val_loader.dataset)
    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'transformer_monthly_best.pth')
    if (epoch+1) % 10 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

model.load_state_dict(torch.load('transformer_monthly_best.pth'))
model.eval()
with torch.no_grad():
    y_pred = model(X_test_t).cpu().numpy().squeeze()
print("Transformer测试集性能:", model_evaluate(y_test_seq, y_pred))