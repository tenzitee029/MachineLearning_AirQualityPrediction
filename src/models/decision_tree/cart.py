from dataclasses import dataclass
import numpy as np


@dataclass
class Node:
    prediction: object
    impurity: float
    samples: int
    feature: int | None = None
    threshold: float | None = None
    left: object = None
    right: object = None


class CART:

    def __init__(
        self,
        task,
        max_depth=None,
        feature_names=None,
        class_order=None
    ):

        if task not in ("classification", "regression"):
            raise ValueError("Invalid task")

        if max_depth is not None and max_depth < 1:
            raise ValueError("Max depth must be >= 1 or None")

        self.task = task
        self.max_depth = max_depth
        self.feature_names = feature_names
        self.class_order = class_order

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Invalid training data")

        if len(X) != len(y) or len(y) == 0:
            raise ValueError("Invalid training data size")

        if not np.isfinite(X).all():
            raise ValueError("X contains invalid values")

        self.n_features_in_ = X.shape[1]

        if self.task == "classification":

            observed = set(y.tolist())

            order = list(self.class_order or [])

            self.classes_ = np.array(
                [c for c in order if c in observed]
                + sorted(observed - set(order))
            )

            encoding = {
                c: i
                for i, c in enumerate(self.classes_)
            }

            target = np.array(
                [encoding[v] for v in y],
                dtype=int
            )

        else:

            target = y.astype(float)

            if not np.isfinite(target).all():
                raise ValueError("y contains invalid values")

        self.root_ = self._grow(
            X,
            target,
            0
        )

        return self

    def _node_stats(self, y):

        if self.task == "classification":

            counts = np.bincount(
                y,
                minlength=len(self.classes_)
            )

            p = counts / len(y)

            prediction = self.classes_[
                np.argmax(counts)
            ]

            gini = 1 - np.sum(p ** 2)

            return prediction, float(gini)

        prediction = np.mean(y)

        mse = np.mean(
            (y - prediction) ** 2
        )

        return float(prediction), float(mse)

    def _best_split(self, X, y):

        n = len(y)

        best = None

        tolerance = 1e-10

        for j in range(X.shape[1]):

            order = np.argsort(
                X[:, j],
                kind="stable"
            )

            values = X[order, j]

            target = y[order]

            positions = np.flatnonzero(
                values[:-1] < values[1:]
            ) + 1

            if len(positions) == 0:
                continue

            nl = positions
            nr = n - positions

            if self.task == "classification":

                one_hot = np.eye(
                    len(self.classes_),
                    dtype=float
                )[target]

                counts_l = np.cumsum(
                    one_hot,
                    axis=0
                )[positions - 1]

                counts_r = (
                    one_hot.sum(axis=0)
                    - counts_l
                )

                impurity_l = 1 - np.sum(
                    (counts_l / nl[:, None]) ** 2,
                    axis=1
                )

                impurity_r = 1 - np.sum(
                    (counts_r / nr[:, None]) ** 2,
                    axis=1
                )

            else:

                sums = np.cumsum(target)

                squares = np.cumsum(
                    target ** 2
                )

                sl = sums[positions - 1]

                ql = squares[positions - 1]

                sr = sums[-1] - sl

                qr = squares[-1] - ql

                impurity_l = np.maximum(
                    0,
                    ql / nl - (sl / nl) ** 2
                )

                impurity_r = np.maximum(
                    0,
                    qr / nr - (sr / nr) ** 2
                )

            scores = (
                nl * impurity_l
                + nr * impurity_r
            ) / n

            minimum = scores.min()

            ties = np.flatnonzero(
                np.abs(scores - minimum)
                <= tolerance
            )

            k = ties[
                np.argmin(
                    np.abs(
                        nl[ties] - nr[ties]
                    )
                )
            ]

            threshold = float(
                (
                    values[positions[k] - 1]
                    + values[positions[k]]
                ) / 2
            )

            score = float(scores[k])

            if best is None or score < best[0] - tolerance:

                best = (
                    score,
                    j,
                    threshold
                )

        return best

    def _grow(self, X, y, depth):

        prediction, impurity = self._node_stats(y)

        node = Node(
            prediction=prediction,
            impurity=impurity,
            samples=len(y)
        )

        if (
            self.max_depth is not None
            and depth >= self.max_depth
        ):
            return node

        if len(y) < 2 or impurity <= 1e-12:
            return node

        split = self._best_split(X, y)

        if split is None:
            return node

        if split[0] >= impurity - 1e-10:
            return node

        _, node.feature, node.threshold = split

        mask = (
            X[:, node.feature]
            <= node.threshold
        )

        if not np.any(mask) or np.all(mask):

            node.feature = None
            node.threshold = None

            return node

        node.left = self._grow(
            X[mask],
            y[mask],
            depth + 1
        )

        node.right = self._grow(
            X[~mask],
            y[~mask],
            depth + 1
        )

        return node

    def _predict_one(self, row, max_depth=None):

        node = self.root_

        depth = 0

        while node.feature is not None:

            if (
                max_depth is not None
                and depth >= max_depth
            ):
                break

            if row[node.feature] <= node.threshold:

                node = node.left

            else:

                node = node.right

            depth += 1

        return node.prediction

    def predict(self, X, max_depth=None):

        if not hasattr(self, "root_"):
            raise ValueError("Model has not been trained")

        if max_depth is not None and max_depth < 1:
            raise ValueError("Max depth must be >= 1 or None")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Invalid input shape")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Invalid number of features")

        if not np.isfinite(X).all():
            raise ValueError("X contains invalid values")

        return np.array([
            self._predict_one(row, max_depth)
            for row in X
        ])

    def get_depth(self):

        def calculate_depth(node):

            if node is None or node.feature is None:
                return 0

            return 1 + max(
                calculate_depth(node.left),
                calculate_depth(node.right)
            )

        return calculate_depth(self.root_)

    def format_tree(self, max_depth=None):

        lines = []

        criterion = (
            "Gini"
            if self.task == "classification"
            else "MSE"
        )

        def walk(
            node,
            indent="",
            branch="Root",
            depth=0
        ):

            stats = (
                f"{criterion}={node.impurity:.6f}, "
                f"n={node.samples}"
            )

            stop = (
                max_depth is not None
                and depth >= max_depth
            )

            if node.feature is None or stop:

                value = node.prediction

                if self.task == "regression":

                    value = f"{value:.6f}"

                lines.append(
                    f"{indent}{branch}: "
                    f"prediction={value} ({stats})"
                )

                return

            feature = (
                self.feature_names[node.feature]
                if self.feature_names
                else f"X{node.feature}"
            )

            lines.append(
                f"{indent}{branch}: "
                f"{feature} <= {node.threshold:.8f} "
                f"({stats})"
            )

            walk(
                node.left,
                indent + "    ",
                "True",
                depth + 1
            )

            walk(
                node.right,
                indent + "    ",
                "False",
                depth + 1
            )

        walk(self.root_)

        return "\n".join(lines)