from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

print("\nРазмер датасета:")
print(df.shape)

print("\nСтолбцы:")
print(df.columns.tolist())

print("\nТипы данных:")
print(df.dtypes)

print("\nПропущенные значения:")
print(df.isnull().sum())

print("\nКоличество дубликатов:")
print(df.duplicated().sum())

print("\nСтатистика:")
print(df.describe())

print("\nКоличество транзакций по классам:")
print(df["class"].value_counts())

print("\nПроцентное распределение:")
print(df["class"].value_counts(normalize=True) * 100)