from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

df["signup_time"] = pd.to_datetime(df["signup_time"])
df["purchase_time"] = pd.to_datetime(df["purchase_time"])

df["time_to_purchase"] = (
    df["purchase_time"] - df["signup_time"]
).dt.total_seconds()

df["time_group"] = pd.cut(
    df["time_to_purchase"],
    bins=[0, 60, 3600, 86400, 604800, float("inf")],
    labels=[
        "До 1 минуты",
        "1 минута - 1 час",
        "1 час - 1 день",
        "1 день - 7 дней",
        "Более 7 дней"
    ],
    include_lowest=True
)

# Расчет статистики
time_stats = df.groupby(
    "time_group", observed=True
)["class"].agg(["count", "sum", "mean"])

fraud_rate = time_stats["mean"] * 100

print("\nСтатистика по времени до покупки:")
print(time_stats)

print("\nДоля мошеннических транзакций:")
print(fraud_rate)

# Построение графика
plt.figure(figsize=(10, 6))

plt.bar(
    fraud_rate.index.astype(str),
    fraud_rate.values,
    color="indianred"
)

plt.title("Зависимость мошенничества от времени до покупки")
plt.ylabel("Доля мошеннических транзакций (%)")
plt.xlabel("Время после регистрации")

for i, value in enumerate(fraud_rate.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, 110)
plt.xticks(rotation=15)
plt.tight_layout()

# Сохранение графика
plt.savefig(
    RESULTS_DIR / "fraud_by_time.png",
    dpi=300
)

plt.close()