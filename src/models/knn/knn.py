import numpy as np


# ==============================================================================
# CÁC HÀM TOÁN HỌC CƠ BẢN
# ==============================================================================

def compute_manhattan(X, x):
    """Tính khoảng cách Manhattan từ x đến các mẫu trong tập Train."""
    return np.sum(np.abs(X - x), axis=1)


# ==============================================================================
# KNN ĐA NHIỆM (MULTI-TASK)
# ==============================================================================

class MultiTaskKNNScratch:
    """
    KNN đa nhiệm sử dụng chung K láng giềng và trọng số đặc trưng
    để thực hiện đồng thời Phân loại (category) và Hồi quy (aqi).

    Trọng số đặc trưng được tối ưu dựa trên kết quả của cả hai
    nhiệm vụ trên tập Validation.
    """

    def __init__(self, k=3, feature_weights=None):
        if not isinstance(k, int) or k < 1:
            raise ValueError("K phải là số nguyên dương")

        self.k = k
        self.feature_weights = feature_weights
        self.X_train = None
        self.X_train_weighted = None
        self.y_train_cls = None
        self.y_train_reg = None
        self.num_classes = 0

    def fit(self, X, y_cls, y_reg, num_classes):
        X = np.asarray(X, dtype=np.float64)
        y_cls = np.asarray(y_cls)
        y_reg = np.asarray(y_reg, dtype=np.float64)

        if X.ndim != 2 or y_cls.ndim != 1 or y_reg.ndim != 1:
            raise ValueError("Dữ liệu đầu vào không hợp lệ")

        if len(X) != len(y_cls) or len(X) != len(y_reg):
            raise ValueError("Số mẫu và số nhãn không bằng nhau")

        if self.k > len(X):
            raise ValueError("K không được lớn hơn số mẫu Train")

        if not np.isfinite(X).all() or not np.isfinite(y_reg).all():
            raise ValueError("Dữ liệu chứa giá trị không hợp lệ")

        if not np.issubdtype(y_cls.dtype, np.integer):
            raise ValueError("Nhãn phân loại phải là số nguyên")

        if num_classes < 1 or np.any(y_cls < 0) or np.any(y_cls >= num_classes):
            raise ValueError("Nhãn phân loại không hợp lệ")

        if self.feature_weights is None:
            weights = np.ones(X.shape[1], dtype=np.float64)
        else:
            weights = np.asarray(self.feature_weights, dtype=np.float64)

        if (
            weights.shape != (X.shape[1],)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
        ):
            raise ValueError("Trọng số đặc trưng không hợp lệ")

        self.feature_weights = weights.copy()
        self.X_train = X

        # Nhân trọng số trước để tính Manhattan có trọng số nhanh hơn.
        self.X_train_weighted = X * self.feature_weights

        # Lưu đồng thời nhãn phân loại và giá trị hồi quy.
        self.y_train_cls = y_cls.astype(np.int64)
        self.y_train_reg = y_reg
        self.num_classes = num_classes

        return self

    def kneighbors(self, X, n_neighbors=None):
        """Tìm tập láng giềng dùng chung cho cả hai nhiệm vụ."""
        if self.X_train is None:
            raise ValueError("Mô hình chưa được huấn luyện")

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Số đặc trưng không hợp lệ")

        if not np.isfinite(X).all():
            raise ValueError("X chứa giá trị không hợp lệ")

        k = self.k if n_neighbors is None else n_neighbors

        if not 1 <= k <= len(self.X_train):
            raise ValueError("Số láng giềng không hợp lệ")

        neighbors = np.empty((len(X), k), dtype=np.int64)

        for i, x in enumerate(X):
            # 1. Tính khoảng cách Manhattan có trọng số.
            distances = compute_manhattan(
                self.X_train_weighted,
                x * self.feature_weights
            )

            # 2. Sắp xếp khoảng cách và chọn K láng giềng gần nhất.
            indices = np.argsort(distances, kind="stable")
            neighbors[i] = indices[:k]

        return neighbors

    def predict_from_neighbors(self, neighbors, k=None):
        k = self.k if k is None else k

        if not 1 <= k <= neighbors.shape[1]:
            raise ValueError("Số láng giềng không hợp lệ")

        selected = neighbors[:, :k]

        # 3. Phân loại: bỏ phiếu đa số.
        cls_neighbors = self.y_train_cls[selected]

        preds_cls = np.array([
            np.argmax(np.bincount(labels, minlength=self.num_classes))
            for labels in cls_neighbors
        ], dtype=np.int64)

        # 4. Hồi quy: trung bình AQI của cùng K láng giềng.
        preds_reg = np.mean(self.y_train_reg[selected], axis=1)

        return preds_cls, preds_reg

    def predict(self, X):
        """Trả về đồng thời (y_pred_cls, y_pred_reg)."""
        neighbors = self.kneighbors(X)

        return self.predict_from_neighbors(neighbors)