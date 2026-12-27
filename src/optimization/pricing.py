import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.prediction.preprocessing import features


def price_scenarios(model: Pipeline, row: pd.Series, base_price: float,
                    spread: float, match_competitor: bool = False) -> pd.DataFrame:
    """Evaluate ten fares, optionally moving the competing fare with our own."""
    prices = base_price * np.linspace(1 - spread, 1 + spread, 10)
    scenarios = pd.DataFrame([row.to_dict()] * len(prices))
    scenarios["price"] = prices
    if match_competitor:
        scenarios["competitor_price"] = prices * 1.1
    demand = model.predict(features(scenarios)).clip(min=0)
    if match_competitor:
        demand = demand.round()
    return pd.DataFrame({"price": prices, "demand": demand, "revenue": prices * demand})


def best_fare(scenarios: pd.DataFrame) -> pd.Series:
    return scenarios.loc[scenarios.revenue.idxmax()]
