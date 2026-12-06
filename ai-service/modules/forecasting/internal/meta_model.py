"""Meta-model (Step 4.6): a heavily regularised linear blend of the LSTM and
XGBoost signals into one 20-day expected-return estimate.

Pure NumPy (no sklearn / torch), so inference in Step 4.7 stays light.

Design constraints, driven by the data:
- Only ~180 independent validation dates exist, so the model has just two
  inputs and a strong ridge penalty. It may learn "ignore both signals" and
  collapse to the prior mean; that is an acceptable, honest outcome.
- It is fit on OUT-OF-SAMPLE base-model predictions (validation split), never
  on train-split predictions, which are in-sample and would overstate skill.
- Sentiment is NOT an input (only ~30 days of headlines exist, so no weight
  could be learned); it enters the optimizer as a Black-Litterman view (4.8).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

META_FEATURES = ("lstm_return", "xgb_trend_edge")

# Ridge penalty = RIDGE_ALPHA_PER_SAMPLE * n on standardised features.
RIDGE_ALPHA_PER_SAMPLE = 1.0
MIN_FIT_SAMPLES = 100
CV_FOLDS = 6
# Targets look 20 trading days (~28 calendar days) ahead, so training rows this
# close to a test fold would share information with it.
CV_EMBARGO_CALENDAR_DAYS = 30


class MetaModelError(ValueError):
    """Raised when the meta-model cannot be fit or applied safely."""


def build_meta_features(lstm_return: np.ndarray, trend_proba: np.ndarray) -> np.ndarray:
    """(n, 2): LSTM return forecast and XGBoost edge P(up) - 0.5."""
    lstm_return = np.asarray(lstm_return, dtype=float)
    trend_proba = np.asarray(trend_proba, dtype=float)
    if lstm_return.shape != trend_proba.shape or lstm_return.ndim != 1:
        raise MetaModelError("lstm_return and trend_proba must be 1-D and the same length")
    return np.column_stack([lstm_return, trend_proba - 0.5])


@dataclass(frozen=True)
class RidgeMeta:
    feature_names: tuple[str, ...]
    x_mean: np.ndarray
    x_std: np.ndarray
    coef: np.ndarray  # on standardised features
    intercept: float
    alpha: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != len(self.feature_names):
            raise MetaModelError(
                f"expected (n, {len(self.feature_names)}) features, got {features.shape}"
            )
        if not np.isfinite(features).all():
            raise MetaModelError("features contain NaN/inf")
        return self.intercept + ((features - self.x_mean) / self.x_std) @ self.coef

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names),
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
            "alpha": float(self.alpha),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RidgeMeta":
        return cls(
            feature_names=tuple(data["feature_names"]),
            x_mean=np.asarray(data["x_mean"], dtype=float),
            x_std=np.asarray(data["x_std"], dtype=float),
            coef=np.asarray(data["coef"], dtype=float),
            intercept=float(data["intercept"]),
            alpha=float(data["alpha"]),
        )

    def raw_coefficients(self) -> dict[str, float]:
        """Slope per raw feature unit (coef / std), for reporting."""
        return {n: float(c / s) for n, c, s in zip(self.feature_names, self.coef, self.x_std)}


def fit_ridge_meta(
    features: np.ndarray,
    target: np.ndarray,
    alpha_per_sample: float = RIDGE_ALPHA_PER_SAMPLE,
    feature_names: tuple[str, ...] = META_FEATURES,
    anchor: float | None = None,
) -> RidgeMeta:
    """Ridge on standardised features.

    `anchor` fixes the intercept (the prior mean forecast, normally the TRAIN
    mean return). With centred features the slopes are unaffected, and a model
    that learns nothing predicts exactly the anchor. Without it the intercept
    is the fitting sample's own mean, which would turn a regime difference
    between periods into spurious "skill" or "error".
    """
    features = np.asarray(features, dtype=float)
    target = np.asarray(target, dtype=float)
    if features.ndim != 2 or features.shape[1] != len(feature_names):
        raise MetaModelError(f"expected (n, {len(feature_names)}) features, got {features.shape}")
    if target.shape != (features.shape[0],):
        raise MetaModelError("target must be 1-D with one value per feature row")
    if features.shape[0] < MIN_FIT_SAMPLES:
        raise MetaModelError(
            f"need at least {MIN_FIT_SAMPLES} samples to fit, got {features.shape[0]}"
        )
    if not (np.isfinite(features).all() and np.isfinite(target).all()):
        raise MetaModelError("features/target contain NaN/inf")

    n = features.shape[0]
    x_mean = features.mean(axis=0)
    x_std = features.std(axis=0)
    # A constant column carries no information; give it zero weight, not a blow-up.
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    z = (features - x_mean) / x_std

    intercept = float(target.mean()) if anchor is None else float(anchor)
    alpha = alpha_per_sample * n
    gram = z.T @ z + alpha * np.eye(z.shape[1])
    # z is centred, so z.T @ 1 == 0: centring on the sample mean gives the same slopes.
    coef = np.linalg.solve(gram, z.T @ (target - target.mean()))
    return RidgeMeta(tuple(feature_names), x_mean, x_std, coef, intercept, alpha)


def expanding_time_folds(
    dates: np.ndarray,
    n_folds: int = CV_FOLDS,
    embargo_days: int = CV_EMBARGO_CALENDAR_DAYS,
    min_train: int = MIN_FIT_SAMPLES,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological expanding-window folds -> [(train_idx, test_idx), ...].

    Unique dates are cut into `n_folds` contiguous chunks; chunk k is tested
    against a model fit only on rows dated more than `embargo_days` before
    chunk k starts. The first chunk never has training data, and chunks with
    fewer than `min_train` training rows are skipped.
    """
    dates = np.asarray(dates).astype("datetime64[D]")
    unique = np.unique(dates)
    if n_folds < 2 or len(unique) < n_folds:
        raise MetaModelError("not enough dates for the requested number of folds")

    folds = []
    for chunk in np.array_split(unique, n_folds)[1:]:
        start = chunk[0]
        test_idx = np.flatnonzero((dates >= chunk[0]) & (dates <= chunk[-1]))
        train_idx = np.flatnonzero(dates < start - np.timedelta64(embargo_days, "D"))
        if len(train_idx) >= min_train and len(test_idx) > 0:
            folds.append((train_idx, test_idx))
    if not folds:
        raise MetaModelError("no fold has enough training rows")
    return folds


def cross_val_predict(
    features: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray,
    n_folds: int = CV_FOLDS,
    embargo_days: int = CV_EMBARGO_CALENDAR_DAYS,
    alpha_per_sample: float = RIDGE_ALPHA_PER_SAMPLE,
    anchor: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-sample meta predictions. Returns (pred, covered); rows not
    covered by any test fold (the first chunk) are NaN / False."""
    pred = np.full(len(target), np.nan)
    covered = np.zeros(len(target), dtype=bool)
    for train_idx, test_idx in expanding_time_folds(dates, n_folds, embargo_days):
        model = fit_ridge_meta(
            features[train_idx], target[train_idx], alpha_per_sample, anchor=anchor
        )
        pred[test_idx] = model.predict(features[test_idx])
        covered[test_idx] = True
    return pred, covered
