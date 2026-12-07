from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 25, 35, 45, 55, 65, float("inf")],
    labels=[
        "До 25",
        "26-35",
        "36-45",
        "46-55",
        "56-65",
        "Старше 65"
    ],
    include_lowest=True
)

age_stats = df.groupby(
    "age_group", observed=True
)["class"].agg(["count", "sum", "mean"])

fraud_by_age = age_stats["mean"] * 100

print("\nСтатистика по возрасту пользователей:")
print(age_stats)

print("\nДоля мошенничества по возрасту:")
print(fraud_by_age)

plt.figure(figsize=(10, 6))

plt.bar(
    fraud_by_age.index.astype(str),
    fraud_by_age.values,
    color="indianred"
)

plt.title("Зависимость мошенничества от возраста")
plt.xlabel("Возраст пользователя")
plt.ylabel("Доля мошеннических транзакций (%)")

for i, value in enumerate(fraud_by_age.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, fraud_by_age.max() * 1.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fraud_by_age.png",
    dpi=300
)

plt.close()