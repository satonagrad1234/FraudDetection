from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

source_stats = df.groupby("source")["class"].agg(
    ["count", "sum", "mean"]
)

fraud_by_source = source_stats["mean"] * 100

print("\nСтатистика по источникам привлечения:")
print(source_stats)

print("\nДоля мошенничества по источникам:")
print(fraud_by_source)

plt.figure(figsize=(8, 5))

plt.bar(
    fraud_by_source.index,
    fraud_by_source.values,
    color="indianred"
)

plt.title("Зависимость мошенничества от источника привлечения")
plt.xlabel("Источник привлечения")
plt.ylabel("Доля мошеннических транзакций (%)")

for i, value in enumerate(fraud_by_source.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, fraud_by_source.max() * 1.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fraud_by_source.png",
    dpi=300
)

plt.close()