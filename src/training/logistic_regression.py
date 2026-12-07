from sklearn.linear_model import LogisticRegression
from training_utils import train_model

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

if __name__ == "__main__":
    train_model(model, "logistic_regression")