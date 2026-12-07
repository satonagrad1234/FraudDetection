from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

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

    # Расчет ROC-кривой
    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )

    auc = roc_auc_score(
        y_test, probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Случайный классификатор"
)

plt.title("ROC-кривые моделей")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "roc_curves.png",
    dpi=300
)

plt.close()

print("\nROC-кривые успешно построены")