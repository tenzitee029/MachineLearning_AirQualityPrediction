import numpy as np


# ==============================================================================
# CÁC HÀM TOÁN HỌC CƠ BẢN (KHỚP BÀI GIẢI TAY)
# ==============================================================================

def compute_manhattan(X, x):
    """Tính khoảng cách Manhattan từ x đến các mẫu trong tập Train."""
    return np.sum(np.abs(X - x), axis=1)


# ==============================================================================
# LỚP CƠ SỞ DÙNG CHUNG CHO KNN
# ==============================================================================

class KNNBase:
    def __init__(self, k=3):
        if not isinstance(k, int) or k < 1:
            raise ValueError("K phải là số nguyên dương")

        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """KNN lưu tập Train để sử dụng khi dự đoán."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Dữ liệu đầu vào không hợp lệ")

        if len(X) != len(y):
            raise ValueError("Số mẫu X và y không bằng nhau")

        if self.k > len(X):
            raise ValueError("K không được lớn hơn số mẫu Train")

        if not np.isfinite(X).all():
            raise ValueError("X chứa giá trị không hợp lệ")

        self.X_train = X
        self.y_train = y

        return self

    def kneighbors(self, X, n_neighbors=None):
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
            # Bước 1: Tính khoảng cách Manhattan
            distances = compute_manhattan(self.X_train, x)

            # Bước 2: Sắp xếp khoảng cách tăng dần
            sorted_indices = np.argsort(distances, kind="stable")

            # Bước 3: Chọn K láng giềng gần nhất
            neighbors[i] = sorted_indices[:k]

        return neighbors


# ==============================================================================
# 1. KNN PHÂN LOẠI (CLASSIFICATION)
# ==============================================================================

class KNNClassifierScratch(KNNBase):
    def __init__(self, k=3):
        super().__init__(k)
        self.num_classes = 0

    def fit(self, X, y, num_classes):
        y = np.asarray(y)

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("Nhãn phân loại phải được mã hóa thành số nguyên")

        if num_classes < 1 or np.any(y < 0) or np.any(y >= num_classes):
            raise ValueError("Nhãn phân loại không hợp lệ")

        self.num_classes = num_classes

        return super().fit(X, y)

    def predict_from_neighbors(self, neighbors, k=None):
        k = self.k if k is None else k

        if not 1 <= k <= neighbors.shape[1]:
            raise ValueError("Số láng giềng không hợp lệ")

        y_neighbors = self.y_train[neighbors[:, :k]]
        predictions = np.empty(len(neighbors), dtype=np.int64)

        for i, labels in enumerate(y_neighbors):
            # Bước 4: Đếm số phiếu của từng lớp
            counts = np.bincount(
                labels,
                minlength=self.num_classes
            )

            # Bước 5: Chọn lớp có số phiếu cao nhất
            predictions[i] = np.argmax(counts)

        return predictions

    def predict(self, X):
        neighbors = self.kneighbors(X)

        return self.predict_from_neighbors(neighbors)


# ==============================================================================
# 2. KNN HỒI QUY (REGRESSION)
# ==============================================================================

class KNNRegressorScratch(KNNBase):
    def __init__(self, k=3):
        super().__init__(k)

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)

        if not np.isfinite(y).all():
            raise ValueError("AQI chứa giá trị không hợp lệ")

        return super().fit(X, y)

    def predict_from_neighbors(self, neighbors, k=None):
        k = self.k if k is None else k

        if not 1 <= k <= neighbors.shape[1]:
            raise ValueError("Số láng giềng không hợp lệ")

        y_neighbors = self.y_train[neighbors[:, :k]]

        # Bước 4: Tính trung bình cộng AQI của K láng giềng
        predictions = np.mean(y_neighbors, axis=1)

        return predictions

    def predict(self, X):
        neighbors = self.kneighbors(X)

        return self.predict_from_neighbors(neighbors)