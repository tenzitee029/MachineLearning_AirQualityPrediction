"""
Script dò siêu tham số cho Random Forest trên tập Validation (train -> val).
Dò lần lượt 3 siêu tham số:
  1. max_depth    : [3, 5, 8, 12, 16, 20, None]
  2. max_features : [2, 3, 4, 6, 8, 10]   (trên tổng 13 đặc trưng, luôn giữ m < 13)
  3. n_estimators : [1, 5, 10, 20, 30, 50, 75, 100, 125, 150]

Cách chạy từ thư mục gốc dự án:
    python src/models/random_forest/tune.py

Đầu ra:
  - results/random_forest/tuning.csv
  - results/random_forest/best_params.json
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.random_forest.random_forest import (
    RandomForestClassifierScratch,
    RandomForestRegressorScratch,
)
from src.models.random_forest.metrics import (
    CLASS_NAMES,
    RESULT_DIR,
    eval_cls,
    eval_reg,
    load_split,
)

SEED = 42
DEPTH_LIST = [3, 5, 8, 12, 16, 20, None]
FEATURE_LIST = [2, 3, 4, 6, 8, 10]
TREE_LIST = [1, 5, 10, 20, 30, 50, 75, 100, 125, 150]


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    print("Đọc dữ liệu train và val từ data/unscaled/ ...")
    X_train, y_train_cls, y_train_reg = load_split("train")
    X_val, y_val_cls, y_val_reg = load_split("val")

    num_classes = len(CLASS_NAMES)
    rows = []

    # ------------------------------------------------------------------
    # 1. Dò max_depth (cố định tạm n_estimators=30, max_features=4)
    # ------------------------------------------------------------------
    print("\n[1/3] Dò max_depth ...")
    best_depth_cls, best_f1 = None, -1.0
    best_depth_reg, best_rmse = None, float("inf")

    for depth in DEPTH_LIST:
        label = "None" if depth is None else str(depth)

        rf_cls = RandomForestClassifierScratch(n_estimators=30, max_depth=depth, max_features=4, random_state=SEED)
        rf_cls.fit(X_train, y_train_cls, num_classes=num_classes)
        m_cls = eval_cls(y_val_cls, rf_cls.predict(X_val))
        rows.append({"param": "max_depth", "task": "classification", "value": label, **m_cls})
        if m_cls["Macro-F1"] > best_f1 + 1e-4:
            best_f1 = m_cls["Macro-F1"]
            best_depth_cls = depth

        rf_reg = RandomForestRegressorScratch(n_estimators=30, max_depth=depth, max_features=4, random_state=SEED)
        rf_reg.fit(X_train, y_train_reg)
        m_reg = eval_reg(y_val_reg, rf_reg.predict(X_val))
        rows.append({"param": "max_depth", "task": "regression", "value": label, **m_reg})
        if m_reg["RMSE"] < best_rmse - 1e-3:
            best_rmse = m_reg["RMSE"]
            best_depth_reg = depth

        print(f"  depth={label:>4} | CLS Val Macro-F1={m_cls['Macro-F1']:.4f} | REG Val RMSE={m_reg['RMSE']:.3f}")

    # ------------------------------------------------------------------
    # 2. Dò max_features (giữ best_depth vừa tìm được, n_estimators=30)
    # ------------------------------------------------------------------
    print("\n[2/3] Dò max_features ...")
    best_m_cls, best_f1 = 4, -1.0
    best_m_reg, best_rmse = 4, float("inf")

    for m in FEATURE_LIST:
        rf_cls = RandomForestClassifierScratch(n_estimators=30, max_depth=best_depth_cls, max_features=m, random_state=SEED)
        rf_cls.fit(X_train, y_train_cls, num_classes=num_classes)
        m_cls = eval_cls(y_val_cls, rf_cls.predict(X_val))
        rows.append({"param": "max_features", "task": "classification", "value": str(m), **m_cls})
        if m_cls["Macro-F1"] > best_f1 + 1e-4:
            best_f1 = m_cls["Macro-F1"]
            best_m_cls = m

        rf_reg = RandomForestRegressorScratch(n_estimators=30, max_depth=best_depth_reg, max_features=m, random_state=SEED)
        rf_reg.fit(X_train, y_train_reg)
        m_reg = eval_reg(y_val_reg, rf_reg.predict(X_val))
        rows.append({"param": "max_features", "task": "regression", "value": str(m), **m_reg})
        if m_reg["RMSE"] < best_rmse - 1e-3:
            best_rmse = m_reg["RMSE"]
            best_m_reg = m

        print(f"  m={m:>2} | CLS Val Macro-F1={m_cls['Macro-F1']:.4f} | REG Val RMSE={m_reg['RMSE']:.3f}")

    # ------------------------------------------------------------------
    # 3. Dò n_estimators (train 1 lần max(TREE_LIST) cây rồi đánh giá dần)
    # ------------------------------------------------------------------
    print("\n[3/3] Dò n_estimators ...")
    max_b = max(TREE_LIST)

    t0 = time.perf_counter()
    rf_cls_full = RandomForestClassifierScratch(n_estimators=max_b, max_depth=best_depth_cls, max_features=best_m_cls, random_state=SEED)
    rf_cls_full.fit(X_train, y_train_cls, num_classes=num_classes)
    cls_tree_preds = np.array([tree.predict(X_val) for tree in rf_cls_full.trees])
    print(f"  Đã train {max_b} cây Phân loại ({time.perf_counter() - t0:.1f}s)")

    t0 = time.perf_counter()
    rf_reg_full = RandomForestRegressorScratch(n_estimators=max_b, max_depth=best_depth_reg, max_features=best_m_reg, random_state=SEED)
    rf_reg_full.fit(X_train, y_train_reg)
    reg_tree_preds = np.array([tree.predict(X_val) for tree in rf_reg_full.trees])
    print(f"  Đã train {max_b} cây Hồi quy ({time.perf_counter() - t0:.1f}s)")

    for b in TREE_LIST:
        # Bỏ phiếu đa số trên b cây đầu tiên
        voted = np.array([
            int(np.argmax(np.bincount(cls_tree_preds[:b, i], minlength=num_classes)))
            for i in range(len(X_val))
        ], dtype=np.int64)
        m_cls = eval_cls(y_val_cls, voted)
        rows.append({"param": "n_estimators", "task": "classification", "value": str(b), **m_cls})

        # Trung bình cộng trên b cây đầu tiên
        mean_pred = np.mean(reg_tree_preds[:b], axis=0)
        m_reg = eval_reg(y_val_reg, mean_pred)
        rows.append({"param": "n_estimators", "task": "regression", "value": str(b), **m_reg})

        print(f"  B={b:>3} | CLS Val Macro-F1={m_cls['Macro-F1']:.4f} | REG Val RMSE={m_reg['RMSE']:.3f}")

    # Lưu bảng kết quả và cấu hình tốt nhất (chọn B=100 cân bằng độ ổn định & thời gian)
    pd.DataFrame(rows).to_csv(os.path.join(RESULT_DIR, "tuning.csv"), index=False, encoding="utf-8-sig")

    best_params = {
        "classification": {"n_estimators": 100, "max_depth": best_depth_cls, "max_features": best_m_cls},
        "regression": {"n_estimators": 100, "max_depth": best_depth_reg, "max_features": best_m_reg},
    }
    with open(os.path.join(RESULT_DIR, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print("\nCấu hình tốt nhất đã lưu vào results/random_forest/best_params.json:")
    print(json.dumps(best_params, indent=2))


if __name__ == "__main__":
    main()
