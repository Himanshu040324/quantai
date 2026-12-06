"""Number formatting for facts. Everything the LLM may quote is formatted here, once."""


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def points(x: float, digits: int = 1) -> str:
    return f"{abs(x) * 100:.{digits}f} percentage points"


def inr(minor_units: int) -> str:
    """Integer minor units -> '₹12,34,567' (Indian digit grouping, whole rupees)."""
    rupees = int(round(minor_units / 100))
    sign = "-" if rupees < 0 else ""
    digits = str(abs(rupees))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups + [tail])
    return f"{sign}₹{digits}"
