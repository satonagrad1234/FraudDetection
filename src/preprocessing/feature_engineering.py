from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

df = pd.read_csv(
    PROCESSED_DIR / "data_with_country.csv"
)

df["signup_time"] = pd.to_datetime(df["signup_time"])
df["purchase_time"] = pd.to_datetime(df["purchase_time"])

df = df.sort_values("purchase_time").reset_index(drop=True)

df["time_to_purchase"] = (
    df["purchase_time"] - df["signup_time"]
).dt.total_seconds()

df["log_time_to_purchase"] = np.log1p(
    df["time_to_purchase"]
)

df["signup_hour"] = df["signup_time"].dt.hour
df["signup_day_of_week"] = df["signup_time"].dt.dayofweek

df["purchase_hour"] = df["purchase_time"].dt.hour
df["purchase_day_of_week"] = df["purchase_time"].dt.dayofweek

df["is_weekend"] = (
    df["purchase_day_of_week"] >= 5
).astype(int)


# Подсчет строго предыдущих транзакций
def previous_count(data, column):

    stats = data.groupby(
        [column, "purchase_time"]
    ).size().reset_index(name="count")

    stats = stats.sort_values(
        [column, "purchase_time"]
    )

    stats["previous_count"] = (
        stats.groupby(column)["count"].cumsum()
        - stats["count"]
    )

    merged = data[[column, "purchase_time"]].merge(
        stats[[column, "purchase_time", "previous_count"]],
        on=[column, "purchase_time"],
        how="left"
    )

    return merged["previous_count"].to_numpy()


# Количество предыдущих покупок с устройства
df["device_previous_count"] = previous_count(
    df, "device_id"
)

# Количество предыдущих покупок с IP-адреса
df["ip_previous_count"] = previous_count(
    df, "ip_address"
)

# Повторное использование устройства
df["device_reused"] = (
    df["device_previous_count"] > 0
).astype(int)

df["ip_reused"] = (
    df["ip_previous_count"] > 0
).astype(int)

df = df.drop(columns=[
    "user_id",
    "device_id",
    "ip_address",
    "signup_time"
])

df.to_csv(
    PROCESSED_DIR / "features.csv",
    index=False
)

print("\nПодготовленные признаки:")
print(df.columns.tolist())

print("\nРазмер датасета:")
print(df.shape)

print("\nПервые пять записей:")
print(df.head())

print("\nСоздание признаков завершено")