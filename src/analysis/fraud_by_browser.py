from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "Fraud_Data.csv")

browser_stats = df.groupby("browser")["class"].agg(
    ["count", "sum", "mean"]
)

fraud_by_browser = browser_stats["mean"] * 100

print("\nСтатистика по браузерам:")
print(browser_stats)

print("\nДоля мошенничества по браузерам:")
print(fraud_by_browser)

plt.figure(figsize=(8, 5))

plt.bar(
    fraud_by_browser.index,
    fraud_by_browser.values,
    color="indianred"
)

plt.title("Зависимость мошенничества от браузера")
plt.xlabel("Браузер")
plt.ylabel("Доля мошеннических транзакций (%)")

for i, value in enumerate(fraud_by_browser.values):
    plt.text(i, value, f"{value:.2f}%",
             ha="center", va="bottom")

plt.ylim(0, fraud_by_browser.max() * 1.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fraud_by_browser.png",
    dpi=300
)

plt.close()