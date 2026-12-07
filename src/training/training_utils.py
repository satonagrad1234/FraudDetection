from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def train_model(model, model_name):

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    X_train = train.drop(columns=["class"])
    y_train = train["class"]

    X_val = validation.drop(columns=["class"])
    y_val = validation["class"]

    categorical_features = [
        "source",
        "browser",
        "sex",
        "country"
    ]

    numerical_features = [
        column for column in X_train.columns
        if column not in categorical_features
    ]

    # Преобразование признаков
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # Объединение предобработки и модели
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print(f"\nОбучение модели: {model_name}")

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, probabilities
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    threshold = float(thresholds[best_index])

    # Предсказание класса
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Расчет метрик
    metrics = {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(y_val, predictions),
        "f1_score": f1_score(y_val, predictions),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "average_precision": average_precision_score(
            y_val, probabilities
        )
    }

    print("\nРезультаты на валидационной выборке:")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold
        },
        MODELS_DIR / f"{model_name}.joblib"
    )

    pd.DataFrame([metrics]).to_csv(
        METRICS_DIR / f"{model_name}_validation.csv",
        index=False
    )

    print(f"\nМодель {model_name} успешно сохранена")
