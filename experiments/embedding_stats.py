import numpy as np

BOOTSTRAP_DRAWS = 2000


def bootstrap_mean_difference(candidate: np.ndarray, baseline: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    differences = candidate - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(BOOTSTRAP_DRAWS, len(differences)))
    means = differences[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def label_difference(low: float, high: float) -> str:
    return "noise" if low <= 0 <= high else "real"


def format_difference(candidate: np.ndarray, baseline: np.ndarray) -> str:
    mean, low, high = bootstrap_mean_difference(candidate, baseline)
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}] {label_difference(low, high)}"
