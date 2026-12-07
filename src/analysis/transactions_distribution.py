from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

counts = df["class"].value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    ["Обычные", "Мошеннические"],
    counts.values,
    color=["seagreen", "indianred"]
)

plt.title("Распределение транзакций")
plt.ylabel("Количество транзакций")

for i, value in enumerate(counts.values):
    plt.text(i, value, str(value),
             ha="center", va="bottom")

plt.ylim(0, counts.max() * 1.15)
plt.tight_layout()


plt.savefig(
    RESULTS_DIR / "transactions_distribution.png",
    dpi=300
)

plt.close()