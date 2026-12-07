from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

df["price_group"] = pd.cut(
    df["purchase_value"],
    bins=[0, 20, 40, 60, 80, 100, float("inf")],
    labels=[
        "До 20",
        "20-40",
        "40-60",
        "60-80",
        "80-100",
        "Более 100"
    ],
    include_lowest=True
)

price_stats = df.groupby(
    "price_group", observed=True
)["class"].agg(["count", "sum", "mean"])

fraud_by_price = price_stats["mean"] * 100

print("\nСтатистика по суммам покупки:")
print(price_stats)

print("\nДоля мошенничества по суммам покупки:")
print(fraud_by_price)

plt.figure(figsize=(10, 6))

plt.bar(
    fraud_by_price.index.astype(str),
    fraud_by_price.values,
    color="indianred"
)

plt.title("Зависимость мошенничества от суммы покупки")
plt.xlabel("Сумма покупки")
plt.ylabel("Доля мошеннических транзакций (%)")

for i, value in enumerate(fraud_by_price.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, fraud_by_price.max() * 1.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fraud_by_price.png",
    dpi=300
)

plt.close()