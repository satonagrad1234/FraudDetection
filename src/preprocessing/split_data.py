from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

df = pd.read_csv(
    PROCESSED_DIR / "features.csv"
)

df["purchase_time"] = pd.to_datetime(
    df["purchase_time"]
)

df = df.sort_values(
    "purchase_time"
).reset_index(drop=True)

train_end = int(len(df) * 0.70)
validation_end = int(len(df) * 0.85)

train_boundary = df.iloc[train_end]["purchase_time"]
validation_boundary = df.iloc[validation_end]["purchase_time"]

train = df[
    df["purchase_time"] < train_boundary
].copy()

validation = df[
    (df["purchase_time"] >= train_boundary)
    & (df["purchase_time"] < validation_boundary)
].copy()

test = df[
    df["purchase_time"] >= validation_boundary
].copy()

train = train.drop(columns=["purchase_time"])
validation = validation.drop(columns=["purchase_time"])
test = test.drop(columns=["purchase_time"])

train.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

validation.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False
)

test.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)

print("\nОбучающая выборка:", train.shape)
print("Валидационная выборка:", validation.shape)
print("Тестовая выборка:", test.shape)

for name, dataset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(f"\nРаспределение классов: {name}")
    print(
        dataset["class"].value_counts(
            normalize=True
        ) * 100
    )

print("\nРазделение данных завершено")