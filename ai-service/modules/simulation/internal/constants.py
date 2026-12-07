"""Fixed simulation parameters and the historical stress scenarios."""
from dataclasses import dataclass
from datetime import date

MONTHS_PER_YEAR = 12
DEFAULT_PATHS = 10_000
DEFAULT_SEED = 42
BAND_PERCENTILES = (5, 25, 50, 75, 95)

# Weights arrive rounded to 6 dp from the optimizer; allow that plus float noise.
WEIGHT_SUM_TOLERANCE = 1e-3

# A ticker only takes part in a stress replay if its data covers both window edges
# within this many calendar days (weekends / exchange holidays).
STRESS_EDGE_TOLERANCE_DAYS = 10


@dataclass(frozen=True)
class StressScenario:
    id: str
    name: str
    description: str
    start: date
    end: date


# Windows are the global-equity peak-to-trough, applied to every asset over the same
# dates (Indian equities peaked later in the GFC; the window still contains the fall).
STRESS_SCENARIOS: tuple[StressScenario, ...] = (
    StressScenario(
        id="gfc_2008",
        name="2008 global financial crisis",
        description="Global equity peak (9 Oct 2007) to trough (9 Mar 2009).",
        start=date(2007, 10, 9),
        end=date(2009, 3, 9),
    ),
    StressScenario(
        id="covid_2020",
        name="COVID-19 crash",
        description="Pre-pandemic peak (19 Feb 2020) to trough (23 Mar 2020).",
        start=date(2020, 2, 19),
        end=date(2020, 3, 23),
    ),
)


# Used ONLY when an asset's own history does not cover a stress window. Empty now: every asset in the
# universe has data from 2005, so the 2008 window is replayed on real prices with no substitution.
# The mechanism stays (and is tested) so a future asset with a shorter history can name a proxy;
# every substitution would be reported per asset in the response.
STRESS_PROXIES: dict[str, str] = {}
