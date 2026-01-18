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

# --- Konfigurasi DagsHub ---
# Ganti dengan informasi Anda
DAGSHUB_REPO_NAME = 'model_buildingExp' # Sesuaikan dengan nama repo DagsHub Anda
DAGSHUB_USERNAME = 'muhammadnandaaf' # Sesuaikan dengan username DagsHub Anda

# Inisialisasi DagsHub, ini akan otomatis mengkonfigurasi MLflow jika mlflow=True
print("Menginisialisasi DagsHub...")
dagshub.init(DAGSHUB_REPO_NAME, DAGSHUB_USERNAME, mlflow=True)
print(f"DagsHub diinisialisasi untuk repo: {DAGSHUB_USERNAME}/{DAGSHUB_REPO_NAME}")
print(f"MLflow Tracking URI sekarang seharusnya otomatis diatur ke DagsHub.")

# Set Eksperimen MLflow (nama eksperimen Anda)
MLFLOW_EXPERIMENT_NAME = "Loan_Approval_RF_Advanced" 
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
print(f"Eksperimen MLflow diset ke: {MLFLOW_EXPERIMENT_NAME}")
# --- Akhir Konfigurasi DagsHub ---

# --- Fungsi Pemuatan Data ---
def load_data(train_path, test_path):
    print("Memuat data...")
    try:
        train_df = pd.read_csv(train_path, encoding='latin1') # Gunakan encoding jika perlu
        test_df = pd.read_csv(test_path, encoding='latin1') # Gunakan encoding jika perlu
        print("Data berhasil dimuat.")
        return train_df, test_df
    except FileNotFoundError:
        print(f"Error: Pastikan file ada di {train_path} dan {test_path}")
        return None, None

# --- Fungsi Utama ---
def train_random_forest():
    # Ganti 'namadataset_preprocessing' dengan nama folder Anda jika berbeda
    train_path = "preprocessing_dataset/train_pca.csv" 
    test_path = "preprocessing_dataset/test_pca.csv"

    train_df, test_df = load_data(train_path, test_path)

    if train_df is None:
        return # Hentikan jika data gagal dimuat

    # 2. Pisahkan Fitur & Target
    print("Memisahkan fitur dan target...")
    X_train = train_df.drop("LoanApproved", axis=1)
    y_train = train_df["LoanApproved"]
    X_test = test_df.drop("LoanApproved", axis=1)
    y_test = test_df["LoanApproved"]

    # 4. Definisikan Grid Parameter untuk Random Forest (Gunakan RandomizedSearchCV)
    print("Menyiapkan parameter grid untuk RandomizedSearchCV...")
    param_dist = {
        'n_estimators': [int(x) for x in np.linspace(start = 100, stop = 500, num = 5)],
        'max_features': ['sqrt', 'log2', None], # Ubah dari 'auto' ke 'sqrt'/'log2' atau None
        'max_depth': [int(x) for x in np.linspace(10, 50, num = 5)] + [None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }

    # 5. Mulai Run MLflow
    print("Memulai MLflow Run...")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")
        mlflow.set_tag("Model_Type", "RandomForest") # Tambah tag untuk identifikasi

        # 6. Lakukan Hyperparameter Tuning (RandomizedSearchCV)
        print("Melakukan RandomizedSearchCV...")
        rf = RandomForestClassifier(random_state=42)
        # n_iter = jumlah kombinasi parameter yang akan dicoba
        random_search = RandomizedSearchCV(estimator=rf, param_distributions=param_dist, 
                                           n_iter=20, cv=3, verbose=1, 
                                           random_state=42, n_jobs=-1, scoring='accuracy')
        random_search.fit(X_train, y_train)
        print("RandomizedSearchCV selesai.")

        # 7. Dapatkan Model & Parameter Terbaik
        best_model = random_search.best_estimator_
        best_params = random_search.best_params_
        print(f"Parameter Terbaik: {best_params}")

        # 8. Lakukan Manual Logging
        print("Melakukan Manual Logging...")
        # Log Parameter Terbaik
        mlflow.log_params(best_params)

        # Evaluasi dengan data test
        predictions = best_model.predict(X_test)
        
        # Hitung Metrik Dasar
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        
        print(f"Akurasi Test: {accuracy:.4f}")

        # Log Metrik Dasar
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("best_cv_score", random_search.best_score_)

        # --- LOGGING KUSTOM (Advance) ---
        print("Menambahkan Logging Kustom...")

        # Log Confusion Matrix sebagai Gambar
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=best_model.classes_, yticklabels=best_model.classes_)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path, "plots") # Simpan di subfolder 'plots'
        print(f"Confusion Matrix disimpan dan di-log.")

        # Log Classification Report sebagai File Teks
        report = classification_report(y_test, predictions, target_names=[str(c) for c in best_model.classes_])
        report_path = "classification_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path)
        print(f"Classification Report disimpan dan di-log.")
        
        # Contoh Tambahan: Log Feature Importances Plot
        importances = best_model.feature_importances_
        feature_names = X_train.columns
        feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x=feature_importances.head(15), y=feature_importances.head(15).index) # Tampilkan 15 teratas
        plt.title('Top 15 Feature Importances')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        fi_path = "feature_importances.png"
        plt.savefig(fi_path)
        plt.close()
        mlflow.log_artifact(fi_path, "plots")
        print(f"Feature Importances disimpan dan di-log.")
        # --- Akhir Logging Kustom ---

        # Log Model Terbaik
        mlflow.sklearn.log_model(best_model, "best_random_forest_model")
        print("Manual Logging selesai.")

    print(f"MLflow Run {run_id} selesai. Cek di DagsHub!")

# --- Jalankan Fungsi ---
if __name__ == "__main__":
    train_random_forest()