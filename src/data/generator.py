import numpy as np
import pandas as pd

from config.fleet import FLIGHT_HOURS
from config.settings import END_DATE, ORIGIN, SEED, START_DATE
from src.prediction.preprocessing import calendar_features


def generate_flight_data(start_date=START_DATE, end_date=END_DATE, seed=SEED) -> pd.DataFrame:
    """Simulate one observation per destination and day using a local random stream."""

    rng = np.random.default_rng(seed)
    calendar = {day: calendar_features(day) for day in pd.date_range(start_date, end_date)}
    rows = []
    for destination in FLIGHT_HOURS:
        popularity = rng.uniform(0.5, 1.5) * 100
        for date, flags in calendar.items():
            weekend, holiday, season = flags["weekend"], flags["holiday"], flags["season"]
            baseline = popularity * (1 + 0.3 * weekend) * (1 + 0.5 * season)
            baseline *= (1 + holiday) * rng.normal(1, 0.1)
            base_price = 50 + 70 * season + 30 * holiday + 20 * weekend
            price = base_price * popularity * 0.01 * rng.normal(1, 0.05)
            competitor = price * rng.normal(1.1, 0.15)
            event = rng.integers(1, 6) if rng.random() < 0.05 else 0
            price_effect = -0.7 * (price - base_price) / base_price
            competition = np.clip(0.3 * (competitor - price) / price, -0.3, 0.5)
            demand = baseline * (1 + price_effect + competition + event * 0.15)
            rows.append({
                "date": date, "origin": ORIGIN, "destination": destination, **flags,
                "base_demand": int(baseline), "price": round(price, 2),
                "competitor_price": round(competitor, 2), "special_event": event,
                "actual_demand": max(int(demand), 0),
            })
    return pd.DataFrame(rows)
