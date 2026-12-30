import numpy as np


def safe_divide(a, b):
    return np.divide(
        a,
        b,
        out=np.zeros_like(a, dtype=float),
        where=np.asarray(b) != 0
    )


def confusion_matrix(y_true, y_pred, labels):
    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=int
    )

    label_index = {
        label: i for i, label in enumerate(labels)
    }

    for actual, predicted in zip(y_true, y_pred):
        i = label_index[actual]
        j = label_index[predicted]

        matrix[i, j] += 1

    return matrix


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(np.mean(y_true == y_pred))


def class_statistics(y_true, y_pred, labels):
    matrix = confusion_matrix(
        y_true, y_pred, labels
    )

    tp = np.diag(matrix)
    fp = np.sum(matrix, axis=0) - tp
    fn = np.sum(matrix, axis=1) - tp

    support = np.sum(matrix, axis=1)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    return tp, fp, fn, support, precision, recall, f1


def classification_metrics(y_true, y_pred, labels):
    tp, fp, fn, support, precision, recall, f1 = (
        class_statistics(y_true, y_pred, labels)
    )

    total = np.sum(support)

    tp_sum = np.sum(tp)
    fp_sum = np.sum(fp)
    fn_sum = np.sum(fn)

    precision_micro = float(
        safe_divide(tp_sum, tp_sum + fp_sum)
    )

    recall_micro = float(
        safe_divide(tp_sum, tp_sum + fn_sum)
    )

    f1_micro = float(
        safe_divide(
            2 * precision_micro * recall_micro,
            precision_micro + recall_micro
        )
    )

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision_micro": precision_micro,
        "Recall_micro": recall_micro,
        "F1_micro": f1_micro,

        "Precision_macro": np.mean(precision),
        "Recall_macro": np.mean(recall),
        "F1_macro": np.mean(f1),

        "Precision_weighted": np.sum(
            precision * support
        ) / total,

        "Recall_weighted": np.sum(
            recall * support
        ) / total,

        "F1_weighted": np.sum(
            f1 * support
        ) / total
    }


def classification_report(y_true, y_pred, labels):
    _, _, _, support, precision, recall, f1 = (
        class_statistics(y_true, y_pred, labels)
    )

    rows = []

    for i, label in enumerate(labels):
        rows.append({
            "Class": label,
            "Precision": precision[i],
            "Recall": recall[i],
            "F1": f1[i],
            "Support": support[i]
        })

    return rows


def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(
        mean_squared_error(y_true, y_pred)
    )


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1 - ss_res / ss_tot


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }