from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"
METRICS_DIR = BASE_DIR / "results" / "metrics"

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

X_val = validation.drop(columns=["class"])
y_val = validation["class"]

saved_model = joblib.load(
    MODELS_DIR / "best_model.joblib"
)

pipeline = saved_model["pipeline"]

best_model_name = (
    MODELS_DIR / "best_model.txt"
).read_text(encoding="utf-8").strip()

print("\nАнализ важности признаков")
print("Модель:", best_model_name)

# Расчет важности признаков
importance = permutation_importance(
    pipeline,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=3,
    random_state=42,
    n_jobs=1
)

feature_importance = pd.DataFrame({
    "feature": X_val.columns,
    "importance": importance.importances_mean,
    "std": importance.importances_std
})

feature_importance = feature_importance.sort_values(
    "importance",
    ascending=False
)

print("\nВажность признаков:")
print(feature_importance.to_string(index=False))

# Сохранение таблицы
feature_importance.to_csv(
    METRICS_DIR / "feature_importance.csv",
    index=False
)

# Построение графика
plot_data = feature_importance.sort_values(
    "importance"
)

plt.figure(figsize=(10, 8))

plt.barh(
    plot_data["feature"],
    plot_data["importance"],
    color="steelblue"
)

plt.axvline(0, color="gray", linewidth=1)

plt.title(
    f"Важность признаков: {best_model_name}"
)

plt.xlabel("Снижение Average Precision")
plt.ylabel("Признак")
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nАнализ важности признаков завершен")