"""
Thuật toán Random Forest tự cài đặt (From Scratch) cho 2 bài toán:
  1. Phân loại chất lượng không khí (6 mức VN-AQI) -> dùng Entropy & Information Gain
  2. Hồi quy dự đoán chỉ số AQI liên tục            -> dùng MSE & Độ giảm phương sai

Quy trình đúng 3 bước như bài giải tay:
  - Bước 1: Tạo mẫu Bootstrap (lấy ngẫu nhiên CÓ HOÀN LẠI N mẫu từ tập Train).
  - Bước 2: Xây dựng từng cây quyết định (thử ngưỡng trung điểm t = (v_i + v_{i+1}) / 2,
            chia nhánh Trái <= t và Phải > t, chọn đặc trưng + ngưỡng tốt nhất).
  - Bước 3: Tổng hợp kết quả từ B cây:
            + Phân loại: Bỏ phiếu đa số (Majority Voting).
            + Hồi quy:   Trung bình cộng (Mean).
"""

import numpy as np


class Node:
    """Một nút trong cây quyết định (nút chia hoặc nút lá)."""

    def __init__(self, is_leaf=False, value=None, feature=None, threshold=None, left=None, right=None):
        self.is_leaf = is_leaf
        self.value = value          # Nhãn lớp (Phân loại) hoặc AQI trung bình (Hồi quy)
        self.feature = feature      # Chỉ số cột đặc trưng dùng để chia
        self.threshold = threshold  # Ngưỡng t để so sánh: <= t sang trái, > t sang phải
        self.left = left
        self.right = right


# ==============================================================================
# CÁC HÀM TOÁN HỌC CƠ BẢN (KHỚP BÀI GIẢI TAY)
# ==============================================================================
def compute_entropy(y, num_classes):
    """H(S) = - sum(p_c * log2(p_c))"""
    n = len(y)
    if n == 0:
        return 0.0
    counts = np.bincount(y, minlength=num_classes)
    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / n
            entropy -= p * np.log2(p)
    return float(entropy)


def compute_mse(y):
    """MSE(S) = (1/n) * sum((y_i - mean(y))^2)"""
    if len(y) == 0:
        return 0.0
    mean_y = np.mean(y)
    return float(np.mean((y - mean_y) ** 2))


def create_bootstrap_sample(X, y, rng):
    """Bước 1: Lấy ngẫu nhiên có hoàn lại N mẫu từ tập dữ liệu."""
    n_samples = len(X)
    indices = rng.integers(0, n_samples, size=n_samples)
    return X[indices], y[indices]


# ==============================================================================
# 1. CÂY & RỪNG PHÂN LOẠI (ENTROPY + INFORMATION GAIN)
# ==============================================================================
class DecisionTreeClassifierScratch:
    def __init__(self, max_depth=None, max_features=3):
        self.max_depth = max_depth
        self.max_features = max_features
        self.root = None
        self.num_classes = 0
        self.feature_importances_ = None

    def fit(self, X, y, num_classes, rng):
        self.num_classes = num_classes
        n_features = X.shape[1]
        self._importance = np.zeros(n_features, dtype=np.float64)

        self.root = self._build_tree(X, y, depth=0, rng=rng)

        total = np.sum(self._importance)
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _best_split_one_feature(self, x_col, y, parent_entropy):
        """
        Thử mọi ngưỡng trung điểm t = (v_i + v_{i+1}) / 2 của 1 đặc trưng,
        trả về (IG tốt nhất, ngưỡng t tốt nhất).
        (Dùng cộng dồn sau khi sắp xếp để chạy nhanh mà vẫn đúng 100% công thức.)
        """
        n = len(y)
        order = np.argsort(x_col, kind="mergesort")
        x_sorted = x_col[order]
        y_sorted = y[order]

        if x_sorted[0] == x_sorted[-1]:
            return -1.0, None

        total_counts = np.bincount(y_sorted, minlength=self.num_classes)
        left_counts = np.zeros((n - 1, self.num_classes), dtype=np.int64)
        for c in range(self.num_classes):
            left_counts[:, c] = np.cumsum(y_sorted == c)[:-1]
        right_counts = total_counts - left_counts

        valid = np.where(x_sorted[:-1] < x_sorted[1:])[0]
        if len(valid) == 0:
            return -1.0, None

        n_left = (valid + 1).astype(np.float64)
        n_right = n - n_left

        # Entropy nhánh trái và nhánh phải
        h_left = np.zeros(len(valid), dtype=np.float64)
        h_right = np.zeros(len(valid), dtype=np.float64)
        for c in range(self.num_classes):
            pl = left_counts[valid, c] / n_left
            pr = right_counts[valid, c] / n_right
            ml = pl > 0
            mr = pr > 0
            h_left[ml] -= pl[ml] * np.log2(pl[ml])
            h_right[mr] -= pr[mr] * np.log2(pr[mr])

        # Information Gain = H_cha - (n_trái/n)*H_trái - (n_phải/n)*H_phải
        gains = parent_entropy - (n_left / n) * h_left - (n_right / n) * h_right
        best_idx = int(np.argmax(gains))
        pos = int(valid[best_idx])
        best_threshold = float((x_sorted[pos] + x_sorted[pos + 1]) / 2.0)
        return float(gains[best_idx]), best_threshold

    def _build_tree(self, X, y, depth, rng):
        n_samples, n_features = X.shape
        parent_entropy = compute_entropy(y, self.num_classes)
        majority_class = int(np.argmax(np.bincount(y, minlength=self.num_classes)))

        # Điều kiện dừng: thuần túy, đạt max_depth, hoặc ít hơn 2 mẫu
        if parent_entropy <= 1e-12 or n_samples < 2:
            return Node(is_leaf=True, value=majority_class)
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(is_leaf=True, value=majority_class)

        # Chọn ngẫu nhiên m đặc trưng tại nút hiện tại
        m = min(self.max_features, n_features)
        candidate_features = np.sort(rng.choice(n_features, size=m, replace=False))

        best_gain = -1.0
        best_feat = None
        best_thresh = None
        for feat_idx in candidate_features:
            gain, thresh = self._best_split_one_feature(X[:, feat_idx], y, parent_entropy)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = int(feat_idx)
                best_thresh = thresh

        if best_feat is None or best_gain <= 1e-12:
            return Node(is_leaf=True, value=majority_class)

        self._importance[best_feat] += n_samples * best_gain

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1, rng)
        return Node(is_leaf=False, feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X):
        preds = np.empty(len(X), dtype=np.int64)
        for i, row in enumerate(X):
            node = self.root
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            preds[i] = node.value
        return preds


class RandomForestClassifierScratch:
    def __init__(self, n_estimators=100, max_depth=16, max_features=8, bootstrap=True, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees = []
        self.num_classes = 0
        self.feature_importances_ = None

    def fit(self, X, y, num_classes):
        self.num_classes = num_classes
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        imp_sum = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.n_estimators):
            # Bước 1: Tạo mẫu Bootstrap
            X_sub, y_sub = create_bootstrap_sample(X, y, rng) if self.bootstrap else (X, y)
            # Bước 2: Xây cây quyết định
            tree = DecisionTreeClassifierScratch(max_depth=self.max_depth, max_features=self.max_features)
            tree.fit(X_sub, y_sub, num_classes=num_classes, rng=rng)
            self.trees.append(tree)
            imp_sum += tree.feature_importances_

        self.feature_importances_ = imp_sum / self.n_estimators
        return self

    def predict(self, X):
        """Bước 3: Bỏ phiếu đa số (Majority Voting)."""
        all_preds = np.array([tree.predict(X) for tree in self.trees])  # shape: (B, N)
        final = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            counts = np.bincount(all_preds[:, i], minlength=self.num_classes)
            final[i] = int(np.argmax(counts))
        return final


# ==============================================================================
# 2. CÂY & RỪNG HỒI QUY (MSE + ĐỘ GIẢM PHƯƠNG SAI)
# ==============================================================================
class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=None, max_features=8):
        self.max_depth = max_depth
        self.max_features = max_features
        self.root = None
        self.feature_importances_ = None

    def fit(self, X, y, rng):
        n_features = X.shape[1]
        self._importance = np.zeros(n_features, dtype=np.float64)

        self.root = self._build_tree(X, y, depth=0, rng=rng)

        total = np.sum(self._importance)
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _best_split_one_feature(self, x_col, y, parent_mse):
        """
        Thử mọi ngưỡng trung điểm t = (v_i + v_{i+1}) / 2 của 1 đặc trưng,
        trả về (Độ giảm MSE tốt nhất, ngưỡng t tốt nhất).
        """
        n = len(y)
        order = np.argsort(x_col, kind="mergesort")
        x_sorted = x_col[order]
        y_sorted = y[order]

        if x_sorted[0] == x_sorted[-1]:
            return -1.0, None

        # Dịch về trung bình để tính bình phương ổn định số học
        yc = y_sorted - np.mean(y_sorted)
        total_sum = np.sum(yc)
        total_sq = np.sum(yc ** 2)

        left_sum = np.cumsum(yc)[:-1]
        left_sq = np.cumsum(yc ** 2)[:-1]
        right_sum = total_sum - left_sum
        right_sq = total_sq - left_sq

        valid = np.where(x_sorted[:-1] < x_sorted[1:])[0]
        if len(valid) == 0:
            return -1.0, None

        n_left = (valid + 1).astype(np.float64)
        n_right = n - n_left

        # MSE = E[y^2] - (E[y])^2
        mse_left = np.maximum(left_sq[valid] / n_left - (left_sum[valid] / n_left) ** 2, 0.0)
        mse_right = np.maximum(right_sq[valid] / n_right - (right_sum[valid] / n_right) ** 2, 0.0)

        reductions = parent_mse - (n_left / n) * mse_left - (n_right / n) * mse_right
        best_idx = int(np.argmax(reductions))
        pos = int(valid[best_idx])
        best_threshold = float((x_sorted[pos] + x_sorted[pos + 1]) / 2.0)
        return float(reductions[best_idx]), best_threshold

    def _build_tree(self, X, y, depth, rng):
        n_samples, n_features = X.shape
        parent_mse = compute_mse(y)
        leaf_value = float(np.mean(y))

        if parent_mse <= 1e-12 or n_samples < 2:
            return Node(is_leaf=True, value=leaf_value)
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(is_leaf=True, value=leaf_value)

        m = min(self.max_features, n_features)
        candidate_features = np.sort(rng.choice(n_features, size=m, replace=False))

        best_red = -1.0
        best_feat = None
        best_thresh = None
        for feat_idx in candidate_features:
            red, thresh = self._best_split_one_feature(X[:, feat_idx], y, parent_mse)
            if red > best_red + 1e-12:
                best_red = red
                best_feat = int(feat_idx)
                best_thresh = thresh

        if best_feat is None or best_red <= 1e-12:
            return Node(is_leaf=True, value=leaf_value)

        self._importance[best_feat] += n_samples * best_red

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1, rng)
        return Node(is_leaf=False, feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X):
        preds = np.empty(len(X), dtype=np.float64)
        for i, row in enumerate(X):
            node = self.root
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            preds[i] = node.value
        return preds


class RandomForestRegressorScratch:
    def __init__(self, n_estimators=100, max_depth=None, max_features=8, bootstrap=True, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        imp_sum = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.n_estimators):
            # Bước 1: Tạo mẫu Bootstrap
            X_sub, y_sub = create_bootstrap_sample(X, y, rng) if self.bootstrap else (X, y)
            # Bước 2: Xây cây hồi quy
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth, max_features=self.max_features)
            tree.fit(X_sub, y_sub, rng=rng)
            self.trees.append(tree)
            imp_sum += tree.feature_importances_

        self.feature_importances_ = imp_sum / self.n_estimators
        return self

    def predict(self, X):
        """Bước 3: Lấy trung bình cộng dự đoán từ B cây."""
        all_preds = np.array([tree.predict(X) for tree in self.trees])  # shape: (B, N)
        return np.mean(all_preds, axis=0)
