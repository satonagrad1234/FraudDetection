from catboost import CatBoostClassifier
from training_utils import train_model

model = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.1,
    loss_function="Logloss",
    auto_class_weights="Balanced",
    random_seed=42,
    allow_writing_files=False,
    verbose=50
)

if __name__ == "__main__":
    train_model(model, "catboost")