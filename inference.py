import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_pipeline.joblib"
TARGET_COLUMN = "rent_rub"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Прогноз стоимости аренды на сырой тестовой выборке."
    )
    parser.add_argument(
        "--test_path",
        type=Path,
        required=True,
        help="Путь к сырому тестовому CSV-файлу.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    test_path = args.test_path.expanduser().resolve()

    if not test_path.is_file():
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Сохранённая модель не найдена: {MODEL_PATH}")

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


    import modules.preprocessing
    model = joblib.load(MODEL_PATH)
    test = pd.read_csv(test_path, sep="\t", encoding="utf-8-sig")

    if TARGET_COLUMN not in test.columns:
        raise ValueError(
            f"В тестовом файле отсутствует целевой столбец {TARGET_COLUMN!r}."
        )

    X_test = test.drop(columns=TARGET_COLUMN)
    y_test = pd.to_numeric(test[TARGET_COLUMN], errors="raise")
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)

    result = test.copy()
    result["predict"] = predictions

    predictions_path = test_path.with_name(f"{test_path.stem}_predicts.csv")
    metrics_path = test_path.with_name(f"{test_path.stem}_metrics.txt")

    result.to_csv(
        predictions_path,
        sep="\t",
        encoding="utf-8-sig",
        index=False,
    )

    metrics_line = f"R2={r2:.6f}|MAE={mae:.6f}|RMSE={rmse:.6f}"
    metrics_path.write_text(metrics_line, encoding="utf-8")

    print(metrics_line)
    print(f"Прогнозы сохранены: {predictions_path}")
    print(f"Метрики сохранены: {metrics_path}")


if __name__ == "__main__":
    main()
