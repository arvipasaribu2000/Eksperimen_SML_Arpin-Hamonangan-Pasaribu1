"""
automate_Arpin-Hamonangan-Pasaribu.py

Script otomatisasi data preprocessing untuk dataset Telco Customer Churn.
Merupakan konversi langsung dari tahapan eksperimen manual yang dilakukan pada
notebook `Eksperimen_Arpin-Hamonangan-Pasaribu.ipynb` (Kriteria 1 - Skilled,
submission MSML Dicoding).

Struktur tahapan (identik dengan notebook eksperimen):
    1. Load data
    2. Cleaning (drop kolom tidak relevan, perbaiki tipe data, tangani missing value)
    3. Hapus data duplikat
    4. Encoding (binary encoding + one-hot encoding)
    5. Penanganan outlier (IQR)
    6. Scaling fitur numerik (StandardScaler)
    7. Split train/test
    8. Simpan dataset hasil preprocessing yang siap dilatih

Penggunaan:
    python automate_Arpin-Hamonangan-Pasaribu.py
    # atau import sebagai modul:
    from automate_Arpin-Hamonangan-Pasaribu import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data("namadataset_raw/Telco-Customer-Churn.csv")
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Fitur numerik yang akan dinormalisasi & dicek outlier-nya
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Fitur kategorikal biner (Yes/No)
BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

# Fitur kategorikal multi-kelas -> One-Hot Encoding
MULTI_CAT_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]


def load_data(path_or_url: str) -> pd.DataFrame:
    """Memuat dataset dari path lokal ataupun URL."""
    df = pd.read_csv(path_or_url)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: drop kolom ID, perbaiki tipe data, tangani missing value,
    dan hapus duplikat."""
    df = df.copy()

    # Hapus kolom customerID (unique identifier, tidak relevan untuk model)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges berisi whitespace pada beberapa baris -> ubah ke NaN lalu numerik
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    # Isi missing value TotalCharges dengan median
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Hapus data duplikat
    df = df.drop_duplicates()

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan encoding pada target dan fitur kategorikal."""
    df = df.copy()

    # Encoding target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Encoding fitur biner
    for col in BINARY_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # One-Hot Encoding fitur kategorikal multi-kelas
    df = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=True)

    return df


def handle_outliers(df: pd.DataFrame, num_features=NUM_FEATURES) -> pd.DataFrame:
    """Menangani outlier pada fitur numerik menggunakan metode IQR (clipping)."""
    df = df.copy()
    for col in num_features:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)
    return df


def scale_features(df: pd.DataFrame, num_features=NUM_FEATURES, scaler: StandardScaler = None):
    """Melakukan standarisasi (StandardScaler) pada fitur numerik.
    Jika scaler tidak diberikan, akan dibuat dan di-fit baru (mode training)."""
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[num_features] = scaler.fit_transform(df[num_features])
    else:
        df[num_features] = scaler.transform(df[num_features])
    return df, scaler


def preprocess_data(
    input_path: str,
    output_path: str = "preprocessing/Telco-Customer-Churn_preprocessing.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    save: bool = True,
):
    """Fungsi utama otomatisasi preprocessing.

    Menjalankan seluruh pipeline: load -> clean -> encode -> outlier handling ->
    scaling -> split train/test -> simpan hasil.

    Returns
    -------
    X_train, X_test, y_train, y_test : data yang siap dilatih (sudah numerik & bersih)
    """
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_features(df)
    df = handle_outliers(df)
    df, _scaler = scale_features(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if save:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        train_data = X_train.copy()
        train_data["Churn"] = y_train
        test_data = X_test.copy()
        test_data["Churn"] = y_test
        full_data = pd.concat([train_data, test_data], axis=0)
        full_data.to_csv(output_path, index=False)
        print(f"Dataset hasil preprocessing disimpan di: {output_path}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Sesuaikan path berikut jika struktur folder berbeda saat dijalankan mandiri.
    RAW_DATA_PATH = os.path.join("..", "namadataset_raw", "Telco-Customer-Churn.csv")

    # Fallback: jika file raw belum ada secara lokal, ambil langsung dari sumber publik
    if not os.path.exists(RAW_DATA_PATH):
        RAW_DATA_PATH = (
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv"
        )

    X_train, X_test, y_train, y_test = preprocess_data(
        input_path=RAW_DATA_PATH,
        output_path="Telco-Customer-Churn_preprocessing.csv",
    )

    print("Preprocessing otomatis selesai.")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
