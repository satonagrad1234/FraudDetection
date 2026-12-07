from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

saved_model = joblib.load(
    MODELS_DIR / "best_model.joblib"
)

pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

model_name = (
    MODELS_DIR / "best_model.txt"
).read_text(encoding="utf-8").strip()

test = pd.read_csv(DATA_DIR / "test.csv")

normal = test[test["class"] == 0].sample(
    5, random_state=42
)

fraud = test[test["class"] == 1].sample(
    5, random_state=42
)

examples = pd.concat(
    [normal, fraud],
    ignore_index=True
)

examples = examples.sample(
    frac=1, random_state=42
).reset_index(drop=True)

print("=" * 60)
print("СИСТЕМА ВЫЯВЛЕНИЯ МОШЕННИЧЕСКИХ ТРАНЗАКЦИЙ")
print("=" * 60)

print("Используемая модель:", model_name)

for index, row in examples.iterrows():

    transaction = examples.iloc[
        [index]
    ].drop(columns=["class"])

    score = pipeline.predict_proba(
        transaction
    )[0, 1]

    prediction = int(score >= threshold)

    actual = int(row["class"])

    print("\n" + "=" * 60)
    print(f"Транзакция № {index + 1}")
    print("=" * 60)

    print("Сумма покупки:", row["purchase_value"])
    print("Возраст:", row["age"])
    print("Страна:", row["country"])
    print("Браузер:", row["browser"])
    print("Источник:", row["source"])

    print(
        "Секунд после регистрации:",
        row["time_to_purchase"]
    )

    print(
        "Предыдущих покупок с устройства:",
        row["device_previous_count"]
    )

    print(
        "Предыдущих покупок с IP:",
        row["ip_previous_count"]
    )

    print(f"\nОценка риска: {score * 100:.2f}%")

    if prediction == 1:
        print("Прогноз: Подозрительная транзакция")
    else:
        print("Прогноз: Обычная транзакция")

    if actual == 1:
        print("Фактический класс: Мошенничество")
    else:
        print("Фактический класс: Обычная транзакция")

    if prediction == actual:
        print("Результат: ВЕРНО")
    else:
        print("Результат: ОШИБКА")

print("\nДемонстрация завершена")