import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import numpy as np

def load_and_preprocess_data(file_path, device):
    df = pd.read_csv(file_path)
    
    df = df.drop_duplicates()
    df = df.dropna()

    df_x = df.drop(['Label'], axis=1)
    df_y = df['Label']

    x_train, x_test, y_train, y_test = train_test_split(df_x, df_y, test_size=0.3, random_state=1)
    
    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    
    # Resample only the training data
    smote = SMOTE(random_state=42)
    x_train_res, y_train_res = smote.fit_resample(x_train_scaled, y_train)

    # Convert to PyTorch tensors
    X_train_tensor = torch.from_numpy(x_train_res).float().to(device)
    y_train_tensor = torch.from_numpy(y_train_res.to_numpy()).long().to(device)
    X_test_tensor = torch.from_numpy(x_test_scaled).float().to(device)
    y_test_tensor = torch.from_numpy(y_test.to_numpy()).long().to(device)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor