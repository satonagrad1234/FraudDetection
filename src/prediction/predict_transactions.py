from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results" / "predictions"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

saved_model = joblib.load(
    MODELS_DIR / "best_model.joblib"
)

pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

model_name = (
    MODELS_DIR / "best_model.txt"
).read_text(encoding="utf-8").strip()

test = pd.read_csv(DATA_DIR / "test.csv")

X_test = test.drop(columns=["class"])

probabilities = pipeline.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

results = test.copy()

results["fraud_score"] = probabilities
results["predicted_class"] = predictions

results["prediction_result"] = results[
    "predicted_class"
].map({
    0: "Обычная транзакция",
    1: "Подозрительная транзакция"
})

results["correct_prediction"] = (
    results["class"] == results["predicted_class"]
)

results.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nИспользуемая модель:", model_name)
print("Порог классификации:", threshold)
print("Всего проверено транзакций:", len(results))

print(
    "Обычных транзакций по прогнозу:",
    (predictions == 0).sum()
)

print(
    "Подозрительных транзакций по прогнозу:",
    (predictions == 1).sum()
)

print("\nРезультаты предсказаний сохранены")