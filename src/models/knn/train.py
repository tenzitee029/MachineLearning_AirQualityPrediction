"""
Script huấn luyện, đánh giá và lưu mô hình KNN.

Cách chạy từ thư mục gốc dự án:
    python -m src.models.knn.train

Đầu ra:
    - saved_models/knn/knn_classifier.pkl
    - saved_models/knn/knn_regressor.pkl
    - results/knn/summary.txt
    - results/knn/classification_metrics.csv
    - results/knn/regression_metrics.csv
"""

import json
import pickle
import time

import pandas as pd

from src.models.knn.knn import (
    KNNClassifierScratch,
    KNNRegressorScratch
)

from src.models.knn.metrics import (
    CLASS_NAMES,
    MODEL_DIR,
    RESULT_DIR,
    eval_cls,
    eval_reg,
    load_split
)


def load_hyperparameters():
    """Đọc siêu tham số tốt nhất sau khi chạy tune.py."""
    best_path = RESULT_DIR / "best_params.json"

    if not best_path.exists():
        raise FileNotFoundError(
            "Chưa có best_params.json. Hãy chạy tune.py trước."
        )

    with open(best_path, "r", encoding="utf-8") as file:
        best = json.load(file)

    return best["classification"], best["regression"]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    cls_params, reg_params = load_hyperparameters()

    # 1. Đọc dữ liệu đã chuẩn hóa
    print("1. Đọc dữ liệu từ data/processed/ ...")

    X_train, y_train_cls, y_train_reg = load_split("train")
    X_val, y_val_cls, y_val_reg = load_split("val")
    X_test, y_test_cls, y_test_reg = load_split("test")

    print(
        f"   Train: {len(X_train)} | "
        f"Val: {len(X_val)} | "
        f"Test: {len(X_test)} | "
        f"Đặc trưng: {X_train.shape[1]}"
    )

    # 2. Huấn luyện mô hình Phân loại
    print(f"\n2. Huấn luyện KNN Phân loại ({cls_params}) ...")

    start = time.perf_counter()

    knn_cls = KNNClassifierScratch(**cls_params)

    knn_cls.fit(
        X_train,
        y_train_cls,
        num_classes=len(CLASS_NAMES)
    )

    t_cls = time.perf_counter() - start

    print(f"   Xong sau {t_cls:.4f}s")

    # 3. Huấn luyện mô hình Hồi quy
    print(f"\n3. Huấn luyện KNN Hồi quy ({reg_params}) ...")

    start = time.perf_counter()

    knn_reg = KNNRegressorScratch(**reg_params)

    knn_reg.fit(
        X_train,
        y_train_reg
    )

    t_reg = time.perf_counter() - start

    print(f"   Xong sau {t_reg:.4f}s")

    # 4. Lưu mô hình
    with open(MODEL_DIR / "knn_classifier.pkl", "wb") as file:
        pickle.dump(knn_cls, file)

    with open(MODEL_DIR / "knn_regressor.pkl", "wb") as file:
        pickle.dump(knn_reg, file)

    print("\n4. Đã lưu mô hình vào saved_models/knn/")

    # 5. Đánh giá Train / Val / Test
    print("\n5. Đánh giá mô hình ...")

    datasets = {
        "Train": (X_train, y_train_cls, y_train_reg),
        "Val": (X_val, y_val_cls, y_val_reg),
        "Test": (X_test, y_test_cls, y_test_reg)
    }

    cls_res = {}
    reg_res = {}
    predictions = {}

    max_k = max(knn_cls.k, knn_reg.k)

    for split, (X, y_cls, y_reg) in datasets.items():
        print(f"   Đang đánh giá tập {split} ...")

        start = time.perf_counter()

        # Dùng chung kết quả tìm láng giềng cho hai tác vụ
        neighbors = knn_cls.kneighbors(
            X,
            n_neighbors=max_k
        )

        pred_cls = knn_cls.predict_from_neighbors(neighbors)

        pred_reg = knn_reg.predict_from_neighbors(neighbors)

        cls_res[split] = eval_cls(y_cls, pred_cls)

        reg_res[split] = eval_reg(y_reg, pred_reg)

        # Lưu kết quả dự đoán để phục vụ vẽ biểu đồ
        df_pred = pd.DataFrame({
            "aqi_actual": y_reg,
            "aqi_predicted": pred_reg,
            "category_actual": [
                CLASS_NAMES[c] for c in y_cls
            ],
            "category_predicted": [
                CLASS_NAMES[c] for c in pred_cls
            ]
        })

        predictions[split] = df_pred

        df_pred.to_csv(
            RESULT_DIR / f"predictions_{split.lower()}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        elapsed = time.perf_counter() - start

        print(f"   Hoàn thành tập {split} ({elapsed:.2f}s)")

    # 6. Lưu bảng đánh giá
    pd.DataFrame([
        {"Split": split, **metrics}
        for split, metrics in cls_res.items()
    ]).to_csv(
        RESULT_DIR / "classification_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame([
        {"Split": split, **metrics}
        for split, metrics in reg_res.items()
    ]).to_csv(
        RESULT_DIR / "regression_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 7. Ghi tóm tắt kết quả
    lines = [
        "KẾT QUẢ KNN (PHÂN LOẠI + HỒI QUY)",
        "=" * 60,
        "Khoảng cách: Manhattan",
        f"Siêu tham số Phân loại: {cls_params}",
        f"Siêu tham số Hồi quy: {reg_params}",
        "",
        "PHÂN LOẠI:",
        *[
            f"  {split:<5}: "
            f"Acc={v['Accuracy']:.4f} | "
            f"Macro-P={v['Macro-P']:.4f} | "
            f"Macro-R={v['Macro-R']:.4f} | "
            f"Macro-F1={v['Macro-F1']:.4f}"
            for split, v in cls_res.items()
        ],
        "",
        "HỒI QUY:",
        *[
            f"  {split:<5}: "
            f"MAE={v['MAE']:.4f} | "
            f"MSE={v['MSE']:.4f} | "
            f"RMSE={v['RMSE']:.4f} | "
            f"R2={v['R2']:.4f}"
            for split, v in reg_res.items()
        ],
        "",
        "Lưu ý: Đánh giá Train có thể sử dụng chính mẫu "
        "đang được dự đoán làm láng giềng.",
        "",
        "THỬ NGHIỆM DỰ ĐOÁN 5 MẪU ĐẦU TIÊN TRONG TẬP TEST:"
    ]

    for i, row in predictions["Test"].head(5).iterrows():
        lines.append(
            f"  Mẫu {i + 1}: "
            f"AQI thực={row['aqi_actual']:.0f} | "
            f"AQI đoán={row['aqi_predicted']:.2f} | "
            f"Nhãn thực={row['category_actual']} | "
            f"Nhãn đoán={row['category_predicted']}"
        )

    summary_text = "\n".join(lines)

    with open(
        RESULT_DIR / "summary.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(summary_text)

    print("\n" + summary_text)

    print("\nĐã lưu kết quả tại results/knn/")


if __name__ == "__main__":
    main()