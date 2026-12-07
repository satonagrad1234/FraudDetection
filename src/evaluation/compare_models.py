from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import shutil

BASE_DIR = Path(__file__).resolve().parents[2]

METRICS_DIR = BASE_DIR / "results" / "metrics"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"
MODELS_DIR = BASE_DIR / "models"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

model_names = [
    "logistic_regression",
    "random_forest",
    "catboost"
]

results = []

for name in model_names:
    metrics = pd.read_csv(
        METRICS_DIR / f"{name}_validation.csv"
    )
    results.append(metrics)

comparison = pd.concat(
    results, ignore_index=True
)

# Сортировка моделей по F1-score
comparison = comparison.sort_values(
    "f1_score", ascending=False
)

print("\nСравнение моделей:")
print(comparison.to_string(index=False))

comparison.to_csv(
    METRICS_DIR / "validation_comparison.csv",
    index=False
)

best_model = comparison.iloc[0]["model"]

print("\nЛучшая модель:", best_model)

shutil.copyfile(
    MODELS_DIR / f"{best_model}.joblib",
    MODELS_DIR / "best_model.joblib"
)

(MODELS_DIR / "best_model.txt").write_text(
    best_model, encoding="utf-8"
)

columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision"
]

ax = comparison.set_index("model")[columns].plot(
    kind="bar",
    figsize=(12, 7)
)

ax.set_title("Сравнение моделей на валидационной выборке")
ax.set_ylabel("Значение метрики")
ax.set_xlabel("Модель")
ax.set_ylim(0, 1.1)

plt.xticks(rotation=0)
plt.legend(title="Метрики")
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "validation_comparison.png",
    dpi=300
)

plt.close()