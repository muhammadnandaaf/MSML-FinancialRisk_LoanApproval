import os
import numpy as np
import warnings
import sys
import dagshub

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV # Contoh tuning (bisa juga GridSearchCV)
import mlflow
import mlflow.sklearn

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, classification_report

# --- Fungsi Pemuatan Data ---
def load_data(train_path):
    print("Memuat data...")
    try:
        # Gunakan encoding 'latin1' jika Anda mengalami UnicodeDecodeError
        train_df = pd.read_csv(train_path, encoding='latin1') 
        print("Data berhasil dimuat.")
        return train_df
    except FileNotFoundError:
        print(f"Error: Pastikan file ada di {train_path}")
        return None

# --- Fungsi Utama ---
def train_basic_random_forest():
    # Sesuaikan path jika nama folder Anda berbeda
    train_path = "preprocessing_dataset/train_pca.csv" 

    train_df = load_data(train_path)

    if train_df is None:
        return 

    # 2. Pisahkan Fitur (X) dan Target (y)
    print("Memisahkan fitur dan target...")
    X_train = train_df.drop("LoanApproved", axis=1) # Ganti 'LoanApproved' jika perlu
    y_train = train_df["LoanApproved"]

    # 3. Set Eksperimen MLflow (Lokal)
    mlflow.set_experiment("Loan_Approval_RF_Basic") 
    print("Eksperimen MLflow diset.")

    # 4. Aktifkan MLflow Autologging untuk Scikit-Learn
    mlflow.sklearn.autolog()
    print("MLflow Autolog diaktifkan.")

    # 5. Mulai Eksperimen (Run)
    print("Memulai MLflow Run...")
    with mlflow.start_run() as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        
        # 6. Latih Model Random Forest Sederhana (tanpa tuning)
        print("Melatih model Random Forest...")
        # Gunakan parameter default atau beberapa parameter dasar
        model = RandomForestClassifier(n_estimators=100, random_state=42) 
        model.fit(X_train, y_train)
        print("Model selesai dilatih.")

        # Autolog akan otomatis mencatat parameter, metrik dasar, dan model
        
        # (Opsional) Anda bisa menambah evaluasi sederhana jika punya data test
        # Jika Anda memuat test_df, Anda bisa:
        test_df = pd.read_csv("preprocessing_dataset/test_pca.csv", encoding='latin1')
        X_test = test_df.drop("LoanApproved", axis=1)
        y_test = test_df["LoanApproved"]
        score = model.score(X_test, y_test)
        print(f"Skor Test: {score}") 
        # Autolog biasanya juga menangkap skor jika Anda memanggil .score() atau .predict()

        print("Autologging selesai.")

    print("MLflow Run selesai.")

# --- Jalankan Fungsi ---
if __name__ == "__main__":
    train_basic_random_forest()