import pandas as pd

from config.settings import HOLIDAYS

FEATURES = [
    "month", "day", "weekday", "weekend", "holiday", "season",
    "price", "competitor_price", "special_event",
]


def calendar_features(date: pd.Timestamp) -> dict:
    """Include the day before each holiday in the holiday period."""
    season = 1 if date.month in (1, 6, 7, 8, 12) else 0
    if date.month in (3, 4):
        season = 0.7
    tomorrow = date + pd.Timedelta(days=1)
    return {
        "weekday": date.dayofweek,
        "weekend": int(date.dayofweek >= 5),
        "holiday": int(str(date.date()) in HOLIDAYS or str(tomorrow.date()) in HOLIDAYS),
        "season": season,
    }


def features(rows: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(rows["date"])
    return rows.assign(month=dates.dt.month, day=dates.dt.day)[FEATURES]
