import math
import warnings

import numpy as np
import pytest

from modules.forecasting.internal.metrics import spearman_ic


@pytest.mark.parametrize("value", [0.0, 0.1, 0.0123456789, 1e-3, 1 / 3])
@pytest.mark.parametrize("n", [7, 191, 1523])
def test_constant_forecast_gives_nan_without_warnings(value, n):
    actual = np.random.default_rng(0).normal(size=n)
    constant = np.full(n, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert math.isnan(spearman_ic(actual, constant))
        assert math.isnan(spearman_ic(constant, actual))