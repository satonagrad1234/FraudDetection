from sklearn.ensemble import RandomForestClassifier
from training_utils import train_model

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

if __name__ == "__main__":
    train_model(model, "random_forest")