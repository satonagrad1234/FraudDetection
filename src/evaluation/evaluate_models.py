from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(DATA_DIR / "test.csv")

X_test = test.drop(columns=["class"])
y_test = test["class"]

model_names = [
    "logistic_regression",
    "random_forest",
    "catboost"
]

results = []

for name in model_names:

    saved_model = joblib.load(
        MODELS_DIR / f"{name}.joblib"
    )

    pipeline = saved_model["pipeline"]
    threshold = saved_model["threshold"]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Расчет метрик
    metrics = {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "average_precision": average_precision_score(
            y_test, probabilities
        )
    }

    results.append(metrics)

    print(f"\nРезультаты модели {name}:")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

comparison = pd.DataFrame(results)

comparison.to_csv(
    METRICS_DIR / "test_comparison.csv",
    index=False
)

baseline_accuracy = (y_test == 0).mean()

print("\nAccuracy базового алгоритма:")
print(baseline_accuracy)

print("\nИтоговые результаты:")
print(comparison.to_string(index=False))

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

ax.set_title("Сравнение моделей на тестовой выборке")
ax.set_ylabel("Значение метрики")
ax.set_xlabel("Модель")
ax.set_ylim(0, 1.1)

plt.xticks(rotation=0)
plt.legend(title="Метрики")
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "test_comparison.png",
    dpi=300
)

plt.close()