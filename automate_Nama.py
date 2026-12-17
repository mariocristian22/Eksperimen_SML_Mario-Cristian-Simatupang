from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
RAW = BASE.parent / "telco_raw" / "telco_raw.csv"
OUT = BASE / "telco_preprocessing"


def preprocess(raw_path=RAW, out_dir=OUT):
    df = pd.read_csv(raw_path)

    # Bersihkan
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns="customerID").drop_duplicates() 

    # Encoding
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = pd.get_dummies(df, drop_first=True, dtype=int)

    # Bagi data
    X = df.drop(columns="Churn")
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Standarisasi
    num = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X_train[num] = scaler.fit_transform(X_train[num])
    X_test[num] = scaler.transform(X_test[num])

    # Simpan
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(Churn=y_train).to_csv(out_dir / "train.csv", index=False)
    X_test.assign(Churn=y_test).to_csv(out_dir / "test.csv", index=False)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, _, _ = preprocess()
    print(X_train.shape, X_test.shape)