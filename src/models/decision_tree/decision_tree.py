"""
Thuật toán Multi-task Decision Tree tự cài đặt (From Scratch) dựa trên kiến trúc Random Forest,
dự đoán đồng thời 2 tác vụ trên cùng một cây quyết định:
  1. Phân loại chất lượng không khí (6 mức VN-AQI) -> Entropy & Information Gain chuẩn hóa
  2. Hồi quy dự đoán chỉ số AQI liên tục            -> MSE & Độ giảm phương sai chuẩn hóa

Khác với Random Forest (lấy mẫu bootstrap và chọn ngẫu nhiên tập con đặc trưng),
Decision Tree đơn lẻ duyệt toàn bộ đặc trưng trên toàn bộ tập huấn luyện tại mỗi nút chia:
  - Tối ưu điểm tổng hợp: score = norm_IG + norm_MSE_red.
  - Mỗi nút lá lưu đồng thời (nhãn_lớp, aqi_trung_bình).
  - Dự đoán 1 lần trả về cả (y_pred_cls, y_pred_reg).
"""

import numpy as np


class Node:
    """Một nút trong cây quyết định (nút chia hoặc nút lá)."""

    def __init__(self, is_leaf=False, value=None, feature=None, threshold=None, left=None, right=None):
        self.is_leaf = is_leaf
        self.value = value          # Bộ (nhãn_lớp, aqi_trung_bình) tại nút lá
        self.feature = feature      # Chỉ số cột đặc trưng dùng để chia
        self.threshold = threshold  # Ngưỡng t để so sánh: <= t sang trái, > t sang phải
        self.left = left
        self.right = right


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


class MultiTaskDecisionTreeScratch:
    """
    Cây quyết định đa nhiệm: tại mỗi nút chia, duyệt toàn bộ đặc trưng để tối ưu
    tổng hợp độ giảm Entropy (Phân loại) và độ giảm MSE (Hồi quy) đã chuẩn hóa về [0, 1].
    Mỗi nút lá lưu đồng thời (nhãn_lớp, aqi_trung_bình).
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.num_classes = 0
        self.feature_importances_ = None

    def fit(self, X, y_cls, y_reg, num_classes):
        X = np.asarray(X, dtype=np.float64)
        y_cls = np.asarray(y_cls, dtype=np.int64)
        y_reg = np.asarray(y_reg, dtype=np.float64)

        self.num_classes = num_classes
        n_features = X.shape[1]
        self._importance = np.zeros(n_features, dtype=np.float64)

        self.root = self._build_tree(X, y_cls, y_reg, depth=0)

        total = np.sum(self._importance)
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _best_split_one_feature(self, x_col, y_cls, y_reg, parent_entropy, parent_mse):
        n = len(y_cls)
        order = np.argsort(x_col, kind="mergesort")
        x_sorted = x_col[order]
        if x_sorted[0] == x_sorted[-1]:
            return -1.0, None

        valid = np.where(x_sorted[:-1] < x_sorted[1:])[0]
        if len(valid) == 0:
            return -1.0, None

        n_left_all = valid + 1
        n_right_all = n - n_left_all
        size_mask = (n_left_all >= self.min_samples_leaf) & (n_right_all >= self.min_samples_leaf)
        valid = valid[size_mask]
        if len(valid) == 0:
            return -1.0, None

        n_left = (valid + 1).astype(np.float64)
        n_right = n - n_left

        # 1. Độ giảm Entropy chuẩn hóa (Phân loại)
        if parent_entropy > 1e-12:
            y_cls_s = y_cls[order]
            total_counts = np.bincount(y_cls_s, minlength=self.num_classes)
            left_counts = np.zeros((n - 1, self.num_classes), dtype=np.int64)
            for c in range(self.num_classes):
                left_counts[:, c] = np.cumsum(y_cls_s == c)[:-1]
            right_counts = total_counts - left_counts

            h_left = np.zeros(len(valid), dtype=np.float64)
            h_right = np.zeros(len(valid), dtype=np.float64)
            for c in range(self.num_classes):
                pl = left_counts[valid, c] / n_left
                pr = right_counts[valid, c] / n_right
                ml = pl > 0
                mr = pr > 0
                h_left[ml] -= pl[ml] * np.log2(pl[ml])
                h_right[mr] -= pr[mr] * np.log2(pr[mr])
            gains_cls = parent_entropy - (n_left / n) * h_left - (n_right / n) * h_right
            norm_cls = np.maximum(gains_cls, 0.0) / parent_entropy
        else:
            norm_cls = np.zeros(len(valid), dtype=np.float64)

        # 2. Độ giảm MSE chuẩn hóa (Hồi quy)
        if parent_mse > 1e-12:
            y_reg_s = y_reg[order]
            yc = y_reg_s - np.mean(y_reg_s)
            total_sum = np.sum(yc)
            total_sq = np.sum(yc ** 2)
            left_sum = np.cumsum(yc)[:-1]
            left_sq = np.cumsum(yc ** 2)[:-1]
            right_sum = total_sum - left_sum
            right_sq = total_sq - left_sq

            mse_left = np.maximum(left_sq[valid] / n_left - (left_sum[valid] / n_left) ** 2, 0.0)
            mse_right = np.maximum(right_sq[valid] / n_right - (right_sum[valid] / n_right) ** 2, 0.0)
            reds_reg = parent_mse - (n_left / n) * mse_left - (n_right / n) * mse_right
            norm_reg = np.maximum(reds_reg, 0.0) / parent_mse
        else:
            norm_reg = np.zeros(len(valid), dtype=np.float64)

        scores = norm_cls + norm_reg
        best_idx = int(np.argmax(scores))
        pos = int(valid[best_idx])
        best_threshold = float((x_sorted[pos] + x_sorted[pos + 1]) / 2.0)
        return float(scores[best_idx]), best_threshold

    def _build_tree(self, X, y_cls, y_reg, depth):
        n_samples, n_features = X.shape
        parent_entropy = compute_entropy(y_cls, self.num_classes)
        parent_mse = compute_mse(y_reg)
        leaf_cls = int(np.argmax(np.bincount(y_cls, minlength=self.num_classes)))
        leaf_reg = float(np.mean(y_reg))
        leaf_val = (leaf_cls, leaf_reg)

        if (parent_entropy <= 1e-12 and parent_mse <= 1e-12) or n_samples < max(2, self.min_samples_split):
            return Node(is_leaf=True, value=leaf_val)
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(is_leaf=True, value=leaf_val)

        best_score = -1.0
        best_feat = None
        best_thresh = None
        for feat_idx in range(n_features):
            score, thresh = self._best_split_one_feature(
                X[:, feat_idx], y_cls, y_reg, parent_entropy, parent_mse
            )
            if score > best_score + 1e-12:
                best_score = score
                best_feat = int(feat_idx)
                best_thresh = thresh

        if best_feat is None or best_score <= 1e-12:
            return Node(is_leaf=True, value=leaf_val)

        self._importance[best_feat] += n_samples * best_score

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y_cls[left_mask], y_reg[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y_cls[~left_mask], y_reg[~left_mask], depth + 1)
        return Node(is_leaf=False, feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X):
        """Trả về đồng thời (y_pred_cls, y_pred_reg)."""
        X = np.asarray(X, dtype=np.float64)
        preds_cls = np.empty(len(X), dtype=np.int64)
        preds_reg = np.empty(len(X), dtype=np.float64)
        for i, row in enumerate(X):
            node = self.root
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            preds_cls[i], preds_reg[i] = node.value
        return preds_cls, preds_reg

    def get_depth(self):
        """Tính độ sâu thực tế của cây."""
        def _depth(node):
            if node is None or node.is_leaf:
                return 0
            return 1 + max(_depth(node.left), _depth(node.right))

        return _depth(self.root)

    def get_n_leaves(self):
        """Đếm số nút lá của cây."""
        def _leaves(node):
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return _leaves(node.left) + _leaves(node.right)

        return _leaves(self.root)
