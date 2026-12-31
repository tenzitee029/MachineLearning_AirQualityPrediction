"""
Script dò siêu tham số K cho KNN trên tập Validation (train -> val).

Cách chạy từ thư mục gốc dự án:
    python -m src.models.knn.tune

Đầu ra:
    - results/knn/tuning.csv
    - results/knn/best_params.json
"""

import json
import time

import pandas as pd

from src.models.knn.knn import (
    KNNClassifierScratch,
    KNNRegressorScratch
)

from src.models.knn.metrics import (
    CLASS_NAMES,
    RESULT_DIR,
    eval_cls,
    eval_reg,
    load_split
)


K_LIST = list(range(1, 21)) + [25, 30, 40, 50]


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Đọc dữ liệu train và val từ data/processed/ ...")

    X_train, y_train_cls, y_train_reg = load_split("train")
    X_val, y_val_cls, y_val_reg = load_split("val")

    num_classes = len(CLASS_NAMES)

    rows = []

    # ------------------------------------------------------------------
    # 1. Khởi tạo mô hình Classification và Regression
    # ------------------------------------------------------------------

    max_k = max(K_LIST)

    knn_cls = KNNClassifierScratch(k=max_k)

    knn_cls.fit(
        X_train,
        y_train_cls,
        num_classes=num_classes
    )

    knn_reg = KNNRegressorScratch(k=max_k)

    knn_reg.fit(
        X_train,
        y_train_reg
    )

    # ------------------------------------------------------------------
    # 2. Tìm láng giềng trên tập Validation
    # ------------------------------------------------------------------

    print("\nĐang tìm láng giềng trên tập Validation ...")

    start = time.perf_counter()

    neighbors = knn_cls.kneighbors(
        X_val,
        n_neighbors=max_k
    )

    elapsed = time.perf_counter() - start

    print(f"Hoàn thành tìm láng giềng ({elapsed:.2f}s)")

    # ------------------------------------------------------------------
    # 3. Dò K cho Classification và Regression
    # ------------------------------------------------------------------

    best_k_cls = None
    best_f1 = -1.0

    best_k_reg = None
    best_rmse = float("inf")

    print("\n===== KNN TUNING =====")

    for k in K_LIST:

        # Classification: bỏ phiếu đa số
        y_pred_cls = knn_cls.predict_from_neighbors(
            neighbors,
            k=k
        )

        m_cls = eval_cls(
            y_val_cls,
            y_pred_cls
        )

        rows.append({
            "param": "k",
            "task": "classification",
            "value": k,
            **m_cls
        })

        if m_cls["Macro-F1"] > best_f1:
            best_f1 = m_cls["Macro-F1"]
            best_k_cls = k

        # Regression: trung bình cộng AQI
        y_pred_reg = knn_reg.predict_from_neighbors(
            neighbors,
            k=k
        )

        m_reg = eval_reg(
            y_val_reg,
            y_pred_reg
        )

        rows.append({
            "param": "k",
            "task": "regression",
            "value": k,
            **m_reg
        })

        if m_reg["RMSE"] < best_rmse:
            best_rmse = m_reg["RMSE"]
            best_k_reg = k

        print(
            f"K={k:>2} | "
            f"CLS Val Accuracy={m_cls['Accuracy']:.4f} | "
            f"CLS Val Macro-F1={m_cls['Macro-F1']:.4f} | "
            f"REG Val RMSE={m_reg['RMSE']:.4f}"
        )

    # ------------------------------------------------------------------
    # 4. Lưu bảng kết quả và cấu hình tốt nhất
    # ------------------------------------------------------------------

    pd.DataFrame(rows).to_csv(
        RESULT_DIR / "tuning.csv",
        index=False,
        encoding="utf-8-sig"
    )

    best_params = {
        "classification": {
            "k": best_k_cls
        },
        "regression": {
            "k": best_k_reg
        }
    }

    with open(
        RESULT_DIR / "best_params.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(best_params, file, indent=2)

    print("\n===== BEST PARAMETERS =====")

    print(f"Best K Classification: {best_k_cls}")
    print(f"Best Validation Macro-F1: {best_f1:.6f}")

    print(f"\nBest K Regression: {best_k_reg}")
    print(f"Best Validation RMSE: {best_rmse:.6f}")

    print("\nĐã lưu kết quả tại results/knn/")


if __name__ == "__main__":
    main()