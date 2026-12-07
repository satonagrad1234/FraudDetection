from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

df["purchase_time"] = pd.to_datetime(df["purchase_time"])
df = df.sort_values("purchase_time")

df["device_previous_count"] = (
    df.groupby("device_id").cumcount()
)

df["device_group"] = pd.cut(
    df["device_previous_count"],
    bins=[-1, 0, 1, 4, 9, float("inf")],
    labels=[
        "0",
        "1",
        "2-4",
        "5-9",
        "10 и более"
    ]
)

device_stats = df.groupby(
    "device_group", observed=True
)["class"].agg(["count", "sum", "mean"])

fraud_by_device = device_stats["mean"] * 100

print("\nСтатистика использования устройств:")
print(device_stats)

print("\nДоля мошенничества по устройствам:")
print(fraud_by_device)

plt.figure(figsize=(10, 6))

plt.bar(
    fraud_by_device.index.astype(str),
    fraud_by_device.values,
    color="indianred"
)

plt.title("Мошенничество и повторное использование устройств")
plt.xlabel("Количество предыдущих покупок с устройства")
plt.ylabel("Доля мошеннических транзакций (%)")

for i, value in enumerate(fraud_by_device.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, fraud_by_device.max() * 1.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fraud_by_device.png",
    dpi=300
)

plt.close()