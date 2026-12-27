import pandas as pd
from sklearn.pipeline import Pipeline

from src.prediction.preprocessing import calendar_features, features


def predict_demand(model: Pipeline, flights: pd.DataFrame, date: str, origin: str) -> pd.DataFrame:
    """Forecast each route using its average simulated fares and no special events."""
    routes = flights.loc[flights.origin == origin]
    prices = routes.groupby("destination", sort=False)[["price", "competitor_price"]].mean()
    day = pd.Timestamp(date)
    rows = prices.reset_index().assign(
        date=day, origin=origin, special_event=0, **calendar_features(day)
    )
    rows["demand"] = model.predict(features(rows)).clip(min=0).round().astype(int)
    return rows
