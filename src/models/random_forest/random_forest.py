"""
Thuật toán Multi-task Random Forest tự cài đặt (From Scratch) dự đoán đồng thời 2 tác vụ:
  1. Phân loại chất lượng không khí (6 mức VN-AQI) -> Entropy & Information Gain chuẩn hóa
  2. Hồi quy dự đoán chỉ số AQI liên tục            -> MSE & Độ giảm phương sai chuẩn hóa

Một rừng cây duy nhất chia sẻ cấu trúc:
  - Tại mỗi nút chia, tối ưu điểm tổng hợp: score = alpha * norm_IG + (1 - alpha) * norm_MSE_red.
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


def create_bootstrap_sample_multitask(X, y_cls, y_reg, rng):
    """Lấy ngẫu nhiên có hoàn lại N mẫu đồng bộ cho cả 2 nhãn."""
    n_samples = len(X)
    indices = rng.integers(0, n_samples, size=n_samples)
    return X[indices], y_cls[indices], y_reg[indices]


class MultiTaskDecisionTreeScratch:
    """
    Cây quyết định đa nhiệm: tại mỗi nút chia, tối ưu tổng hợp độ giảm Entropy (Phân loại)
    và độ giảm MSE (Hồi quy) đã chuẩn hóa về [0, 1]. Mỗi nút lá lưu (nhãn_lớp, aqi_trung_bình).
    """

    def __init__(self, max_depth=None, max_features=8, alpha=0.5):
        self.max_depth = max_depth
        self.max_features = max_features
        self.alpha = alpha
        self.root = None
        self.num_classes = 0
        self.feature_importances_ = None

    def fit(self, X, y_cls, y_reg, num_classes, rng):
        self.num_classes = num_classes
        n_features = X.shape[1]
        self._importance = np.zeros(n_features, dtype=np.float64)

        self.root = self._build_tree(X, y_cls, y_reg, depth=0, rng=rng)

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

        scores = self.alpha * norm_cls + (1.0 - self.alpha) * norm_reg
        best_idx = int(np.argmax(scores))
        pos = int(valid[best_idx])
        best_threshold = float((x_sorted[pos] + x_sorted[pos + 1]) / 2.0)
        return float(scores[best_idx]), best_threshold

    def _build_tree(self, X, y_cls, y_reg, depth, rng):
        n_samples, n_features = X.shape
        parent_entropy = compute_entropy(y_cls, self.num_classes)
        parent_mse = compute_mse(y_reg)
        leaf_cls = int(np.argmax(np.bincount(y_cls, minlength=self.num_classes)))
        leaf_reg = float(np.mean(y_reg))
        leaf_val = (leaf_cls, leaf_reg)

        if (parent_entropy <= 1e-12 and parent_mse <= 1e-12) or n_samples < 2:
            return Node(is_leaf=True, value=leaf_val)
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(is_leaf=True, value=leaf_val)

        m = min(self.max_features, n_features)
        candidate_features = np.sort(rng.choice(n_features, size=m, replace=False))

        best_score = -1.0
        best_feat = None
        best_thresh = None
        for feat_idx in candidate_features:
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
        left_child = self._build_tree(X[left_mask], y_cls[left_mask], y_reg[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[~left_mask], y_cls[~left_mask], y_reg[~left_mask], depth + 1, rng)
        return Node(is_leaf=False, feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X):
        preds_cls = np.empty(len(X), dtype=np.int64)
        preds_reg = np.empty(len(X), dtype=np.float64)
        for i, row in enumerate(X):
            node = self.root
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            preds_cls[i], preds_reg[i] = node.value
        return preds_cls, preds_reg


class MultiTaskRandomForestScratch:
    """
    Random Forest đa nhiệm: 1 rừng cây duy nhất dự đoán đồng thời cả Phân loại (category)
    và Hồi quy (aqi) từ cùng một tập cây quyết định chia sẻ cấu trúc.
    """

    def __init__(self, n_estimators=100, max_depth=None, max_features=8, alpha=0.5, bootstrap=True, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.alpha = alpha
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees = []
        self.num_classes = 0
        self.feature_importances_ = None

    def fit(self, X, y_cls, y_reg, num_classes):
        self.num_classes = num_classes
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        imp_sum = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.n_estimators):
            if self.bootstrap:
                X_sub, y_cls_sub, y_reg_sub = create_bootstrap_sample_multitask(X, y_cls, y_reg, rng)
            else:
                X_sub, y_cls_sub, y_reg_sub = X, y_cls, y_reg

            tree = MultiTaskDecisionTreeScratch(
                max_depth=self.max_depth,
                max_features=self.max_features,
                alpha=self.alpha,
            )
            tree.fit(X_sub, y_cls_sub, y_reg_sub, num_classes=num_classes, rng=rng)
            self.trees.append(tree)
            imp_sum += tree.feature_importances_

        self.feature_importances_ = imp_sum / self.n_estimators
        return self

    def predict(self, X):
        """Trả về đồng thời (y_pred_cls, y_pred_reg)."""
        n = len(X)
        cls_preds = np.empty((self.n_estimators, n), dtype=np.int64)
        reg_preds = np.empty((self.n_estimators, n), dtype=np.float64)
        for t, tree in enumerate(self.trees):
            cls_preds[t], reg_preds[t] = tree.predict(X)

        final_cls = np.empty(n, dtype=np.int64)
        for i in range(n):
            counts = np.bincount(cls_preds[:, i], minlength=self.num_classes)
            final_cls[i] = int(np.argmax(counts))
        final_reg = np.mean(reg_preds, axis=0)
        return final_cls, final_reg
