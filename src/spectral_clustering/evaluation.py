from numpy.typing import ArrayLike
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def calculate_ari(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Tính Adjusted Rand Index giữa nhãn thật và nhãn dự đoán."""
    return float(adjusted_rand_score(y_true, y_pred))


def calculate_nmi(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Tính Normalized Mutual Information giữa nhãn thật và nhãn dự đoán."""
    return float(normalized_mutual_info_score(y_true, y_pred))
