from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent


def main():
    scripts = [
        # 1. Исследовательский анализ данных
        "src/analysis/data_analysis.py",
        "src/analysis/transactions_distribution.py",
        "src/analysis/fraud_by_time.py",
        "src/analysis/fraud_by_price.py",
        "src/analysis/fraud_by_age.py",
        "src/analysis/fraud_by_source.py",
        "src/analysis/fraud_by_browser.py",
        "src/analysis/fraud_by_device.py",
        "src/analysis/fraud_by_ip.py",

        # 2. Предобработка данных
        "src/preprocessing/clean_data.py",
        "src/preprocessing/ip_to_country.py",
        "src/preprocessing/feature_engineering.py",
        "src/preprocessing/split_data.py",

        # 3. Обучение моделей
        "src/training/logistic_regression.py",
        "src/training/random_forest.py",
        "src/training/catboost_model.py",

        # 4. Оценка и сравнение моделей
        "src/evaluation/compare_models.py",
        "src/evaluation/evaluate_models.py",
        "src/evaluation/confusion_matrix.py",
        "src/evaluation/roc_curve.py",
        "src/evaluation/precision_recall_curve.py",
        "src/evaluation/feature_importance.py",

        # 5. Демонстрация работы лучшей модели
        "src/prediction/predict_transactions.py",
        "src/prediction/demo.py"
    ]

    for script in scripts:
        print("\n" + "=" * 60, flush=True)
        print(f"Запуск: {script}", flush=True)
        print("=" * 60, flush=True)

        subprocess.run(
            [sys.executable, str(BASE_DIR / script)],
            cwd=BASE_DIR,
            check=True
        )

    print("\n" + "=" * 60)
    print("ВСЕ ЭТАПЫ ПРОЕКТА УСПЕШНО ЗАВЕРШЕНЫ!")
    print("=" * 60)

    print("Графики сохранены в results/graphs")
    print("Данные сохранены в data/processed")
    print("Модели сохранены в models")
    print("Метрики сохранены в results/metrics")
    print("Предсказания сохранены в results/predictions")


if __name__ == "__main__":
    main()