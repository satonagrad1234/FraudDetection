from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "Fraud_Data.csv")

print("Исходный размер:", df.shape)

df = df.drop_duplicates()

df["signup_time"] = pd.to_datetime(
    df["signup_time"], errors="coerce"
)

df["purchase_time"] = pd.to_datetime(
    df["purchase_time"], errors="coerce"
)

df = df.dropna()

df = df[df["purchase_time"] >= df["signup_time"]]
df = df[df["purchase_value"] > 0]
df = df[df["age"] > 0]
df = df[df["class"].isin([0, 1])]

df.to_csv(
    PROCESSED_DIR / "cleaned_data.csv",
    index=False
)

print("Размер после очистки:", df.shape)
print("Пропущенных значений:", df.isnull().sum().sum())
print("Очистка данных завершена")