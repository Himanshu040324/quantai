import pytest

torch = pytest.importorskip("torch")

from modules.forecasting.internal.lstm_model import ReturnVolLSTM  # noqa: E402


def test_forward_shape():
    model = ReturnVolLSTM(n_features=13)
    out = model(torch.zeros(4, 60, 13))
    assert out.shape == (4, 2)

    