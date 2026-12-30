"""
Script huấn luyện, đánh giá và lưu mô hình Random Forest (13 đặc trưng).

Cách chạy từ thư mục gốc dự án:
    python src/models/random_forest/train.py

Đầu ra:
  - saved_models/random_forest/rf_classifier.pkl
  - saved_models/random_forest/rf_regressor.pkl
  - results/random_forest/summary.txt
  - results/random_forest/charts/*.png (đủ 3 tập train, val, test + feature_importance)
"""

import json
import os
import pickle
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.random_forest.random_forest import (
    RandomForestClassifierScratch,
    RandomForestRegressorScratch,
)
from src.models.random_forest.metrics import (
    CLASS_NAMES,
    MODEL_DIR,
    RESULT_DIR,
    eval_cls,
    eval_reg,
    load_split,
)
from src.models.random_forest.visualize import save_plots

SEED = 42

# Siêu tham số mặc định (sẽ tự dùng best_params.json nếu đã chạy tune.py)
DEFAULT_CLS_PARAMS = {"n_estimators": 100, "max_depth": None, "max_features": 8}
DEFAULT_REG_PARAMS = {"n_estimators": 100, "max_depth": None, "max_features": 8}


def load_hyperparameters():
    best_path = os.path.join(RESULT_DIR, "best_params.json")
    if os.path.exists(best_path):
        with open(best_path, "r", encoding="utf-8") as f:
            best = json.load(f)
        return best["classification"], best["regression"]
    return DEFAULT_CLS_PARAMS, DEFAULT_REG_PARAMS


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    cls_params, reg_params = load_hyperparameters()

    print("1. Đọc dữ liệu từ data/unscaled/ ...")
    X_train, y_train_cls, y_train_reg = load_split("train")
    X_val, y_val_cls, y_val_reg = load_split("val")
    X_test, y_test_cls, y_test_reg = load_split("test")
    print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)} | Đặc trưng: {X_train.shape[1]}")

    # 2. Huấn luyện mô hình Phân loại
    print(f"\n2. Huấn luyện RF Phân loại ({cls_params}) ...")
    t0 = time.perf_counter()
    rf_cls = RandomForestClassifierScratch(**cls_params, random_state=SEED)
    rf_cls.fit(X_train, y_train_cls, num_classes=len(CLASS_NAMES))
    t_cls = time.perf_counter() - t0
    print(f"   Xong sau {t_cls:.2f}s")

    # 3. Huấn luyện mô hình Hồi quy
    print(f"\n3. Huấn luyện RF Hồi quy ({reg_params}) ...")
    t0 = time.perf_counter()
    rf_reg = RandomForestRegressorScratch(**reg_params, random_state=SEED)
    rf_reg.fit(X_train, y_train_reg)
    t_reg = time.perf_counter() - t0
    print(f"   Xong sau {t_reg:.2f}s")

    # 4. Lưu mô hình
    with open(os.path.join(MODEL_DIR, "rf_classifier.pkl"), "wb") as f:
        pickle.dump(rf_cls, f)
    with open(os.path.join(MODEL_DIR, "rf_regressor.pkl"), "wb") as f:
        pickle.dump(rf_reg, f)
    print(f"\n4. Đã lưu mô hình vào {MODEL_DIR}/")

    # 5. Đánh giá Train / Val / Test
    pred_test_cls = rf_cls.predict(X_test)
    pred_test_reg = rf_reg.predict(X_test)

    cls_res = {
        "Train": eval_cls(y_train_cls, rf_cls.predict(X_train)),
        "Val": eval_cls(y_val_cls, rf_cls.predict(X_val)),
        "Test": eval_cls(y_test_cls, pred_test_cls),
    }
    reg_res = {
        "Train": eval_reg(y_train_reg, rf_reg.predict(X_train)),
        "Val": eval_reg(y_val_reg, rf_reg.predict(X_val)),
        "Test": eval_reg(y_test_reg, pred_test_reg),
    }

    # 6. Ghi tóm tắt & vẽ 3 biểu đồ
    lines = [
        "KẾT QUẢ RANDOM FOREST (PHÂN LOẠI + HỒI QUY)",
        "=" * 60,
        f"Siêu tham số Phân loại: {cls_params} (train {t_cls:.2f}s)",
        f"Siêu tham số Hồi quy  : {reg_params} (train {t_reg:.2f}s)",
        "",
        "PHÂN LOẠI:",
        *[
            f"  {k:<5}: Acc={v['Accuracy']:.4f} | Macro-P={v['Macro-P']:.4f} | Macro-R={v['Macro-R']:.4f} | Macro-F1={v['Macro-F1']:.4f}"
            for k, v in cls_res.items()
        ],
        "",
        "HỒI QUY:",
        *[
            f"  {k:<5}: MAE={v['MAE']:.3f} | RMSE={v['RMSE']:.3f} | R2={v['R2']:.4f}"
            for k, v in reg_res.items()
        ],
        "",
        "THỬ NGHIỆM DỰ ĐOÁN 5 MẪU ĐẦU TIÊN TRONG TẬP TEST:",
    ]
    for i in range(5):
        lines.append(
            f"  Mẫu {i+1}: AQI thực={y_test_reg[i]:3.0f} | AQI đoán={pred_test_reg[i]:6.2f} "
            f"| Nhãn thực={CLASS_NAMES[y_test_cls[i]]:<10} | Nhãn đoán={CLASS_NAMES[pred_test_cls[i]]}"
        )

    summary_text = "\n".join(lines)
    with open(os.path.join(RESULT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    save_plots(rf_cls, rf_reg)

    print("\n" + summary_text)
    print(f"\n5. Đã lưu kết quả tại {RESULT_DIR}/ và 7 biểu đồ tại {RESULT_DIR}/charts/")


if __name__ == "__main__":
    main()
