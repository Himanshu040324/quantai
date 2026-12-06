"""
Centralised money conversion. Amounts cross every API boundary as integers in the
smallest currency unit (paise / cents). The simulation itself needs floats, so this
is the ONE place floats become integer minor units again.
"""
import numpy as np


def to_minor_units(value: float) -> int:
    """Round half-to-even to the nearest whole minor unit."""
    return int(np.rint(value))


def array_to_minor_units(values: np.ndarray) -> list[int]:
    return [int(v) for v in np.rint(values)]
