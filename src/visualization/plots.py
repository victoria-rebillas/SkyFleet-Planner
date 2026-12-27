from contextlib import contextmanager

import pandas as pd
from matplotlib.figure import Figure

from config.settings import FIGURES, ORIGIN, SEED, TRAINING_DESTINATION
from src.optimization.pricing import best_fare
from src.prediction.preprocessing import FEATURES

FARE_LABEL = "Fare (€)"


@contextmanager
def chart(name: str, title: str, xlabel: str, ylabel: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10, 5), layout="constrained")
    ax = figure.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    try:
        yield ax
        figure.savefig(FIGURES / f"{name}.png")
    finally:
        figure.clear()


def plot_data(flights: pd.DataFrame):
    with chart("demand_by_destination", "Daily demand", "Date", "Passengers") as ax:
        for dest, rows in flights.groupby("destination", sort=False):
            if dest in ("PMI", "IBZ", "MAH"):
                ax.plot(rows.date, rows.actual_demand, label=dest)
        ax.legend()
    with chart("price_vs_demand", "Fare and demand", FARE_LABEL, "Passengers") as ax:
        sample = flights.sample(min(1000, len(flights)), random_state=SEED)
        points = ax.scatter(sample.price, sample.actual_demand, c=sample.season,
                            s=12 + 20 * sample.weekend, alpha=0.6)
        ax.figure.colorbar(points, label="Season index")


def plot_training(model, evaluation: pd.DataFrame, scenarios: pd.DataFrame):
    route = f"{ORIGIN}–{TRAINING_DESTINATION}"
    with chart("predicted_vs_actual", f"Demand on {route}", "Date", "Passengers") as ax:
        ax.plot(evaluation.date, evaluation.actual_demand, label="Actual")
        ax.plot(evaluation.date, evaluation.XGBoost, label="XGBoost")
        ax.legend()
    importance = pd.Series(model.named_steps["regressor"].feature_importances_, index=FEATURES)
    with chart("feature_importance", "XGBoost feature importance", "Importance", "") as ax:
        importance.sort_values().plot.barh(ax=ax)
    with chart("price_elasticity", f"Demand on {route}", FARE_LABEL, "Passengers") as ax:
        ax.plot(scenarios.price, scenarios.demand, "o-")
    with chart("price_optimization", f"Revenue on {route}", FARE_LABEL, "Revenue (€)") as ax:
        ax.plot(scenarios.price, scenarios.revenue, "o-")
        price = best_fare(scenarios).price
        ax.axvline(price, color="tomato", linestyle="--", label=f"Best fare €{price:.2f}")
        ax.legend()


def plot_plan(predictions, assignment, scenarios, destination):
    with chart("route_demand", "Forecast demand and fares", "Destination", "Passengers") as ax:
        bars = ax.bar(predictions.destination, predictions.demand)
        ax.bar_label(bars, labels=[f"€{p:.0f}" for p in predictions.price])
        ax.margins(y=0.15)
    with chart("fleet_assignment", "Route profit and load factor", "Destination", "Profit (€)") as ax:
        for aircraft, rows in assignment.groupby("aircraft"):
            bars = ax.bar(rows.destination, rows.profit, label=aircraft)
            ax.bar_label(bars, labels=[f"{load:.1f}%" for load in rows.load_pct])
        if not assignment.empty:
            ax.legend()
        ax.margins(y=0.2)
    with chart("price_sensitivity", f"Fare sensitivity to {destination}", FARE_LABEL, "Passengers") as ax:
        ax.plot(scenarios.price, scenarios.demand, "o-")
        revenue = ax.twinx()
        revenue.set_ylabel("Revenue (€)", color="tomato")
        revenue.plot(scenarios.price, scenarios.revenue, "o-", color="tomato")
        ax.axvline(best_fare(scenarios).price, linestyle="--", color="grey")
