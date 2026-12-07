from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(DATA_DIR / "test.csv")

X_test = test.drop(columns=["class"])
y_test = test["class"]

model_names = [
    "logistic_regression",
    "random_forest",
    "catboost"
]

# Построение матрицы для каждой модели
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

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    print(f"\nМатрица ошибок: {name}")
    print(matrix)

    print("Правильно определенные обычные:", tn)
    print("Ложные срабатывания:", fp)
    print("Пропущенные мошеннические:", fn)
    print("Обнаруженные мошеннические:", tp)

    # Визуализация
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Обычная",
            "Мошенническая"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(f"Матрица ошибок: {name}")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Фактический класс")

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / f"confusion_matrix_{name}.png",
        dpi=300
    )

    plt.close()