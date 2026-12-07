from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

df = pd.read_csv(
    PROCESSED_DIR / "cleaned_data.csv"
)

ip_df = pd.read_csv(
    DATA_DIR / "IpAddress_to_Country.csv"
)

ip_df = ip_df.sort_values(
    "lower_bound_ip_address"
).reset_index(drop=True)

# Получение границ диапазонов
lower_bounds = ip_df[
    "lower_bound_ip_address"
].to_numpy()

upper_bounds = ip_df[
    "upper_bound_ip_address"
].to_numpy()

countries = ip_df["country"].to_numpy()
ip_addresses = df["ip_address"].to_numpy()

# Поиск подходящих диапазонов
indices = np.searchsorted(
    lower_bounds,
    ip_addresses,
    side="right"
) - 1

# Проверка корректности найденных диапазонов
safe_indices = np.maximum(indices, 0)

valid = (
    (indices >= 0)
    & (ip_addresses <= upper_bounds[safe_indices])
)

df["country"] = "Unknown"

df.loc[valid, "country"] = countries[
    indices[valid]
]

print("\nКоличество определенных стран:")
print(df["country"].nunique())

print("\nТоп-10 стран:")
print(df["country"].value_counts().head(10))

print("\nНеопределенные страны:")
print((df["country"] == "Unknown").sum())

df.to_csv(
    PROCESSED_DIR / "data_with_country.csv",
    index=False
)

print("\nОпределение стран завершено")