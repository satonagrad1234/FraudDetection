from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

# Загрузка тестовых данных
test = pd.read_csv(DATA_DIR / "test.csv")

X_test = test.drop(columns=["class"])
y_test = test["class"]

model_names = [
    "logistic_regression",
    "random_forest",
    "catboost"
]

plt.figure(figsize=(9, 7))

for name in model_names:

    saved_model = joblib.load(
        MODELS_DIR / f"{name}.joblib"
    )

    pipeline = saved_model["pipeline"]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    # Расчет PR-кривой
    precision, recall, thresholds = (
        precision_recall_curve(
            y_test, probabilities
        )
    )

    ap = average_precision_score(
        y_test, probabilities
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.4f})"
    )

# Базовый уровень
baseline = y_test.mean()

plt.axhline(
    baseline,
    linestyle="--",
    color="gray",
    label=f"Базовый уровень ({baseline:.4f})"
)

plt.title("Precision-Recall кривые моделей")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "precision_recall_curves.png",
    dpi=300
)

plt.close()

print("\nPR-кривые успешно построены")