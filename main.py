"""Run the flight planning pipeline or a single stage."""

import argparse
import logging

import joblib
import pandas as pd

from config.fleet import FLEET, FLIGHT_HOURS
from config.settings import ANALYSIS_DATE, DATA_FILE, FIGURES, MODEL_FILE, ORIGIN, TRAINING_DESTINATION
from src.data.generator import generate_flight_data
from src.optimization.fleet_assignment import optimize_fleet
from src.optimization.pricing import best_fare, price_scenarios
from src.prediction.predictor import predict_demand
from src.prediction.trainer import train_model
from src.visualization.plots import plot_data, plot_plan, plot_training


def generate() -> pd.DataFrame:
    flights = generate_flight_data()
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    flights.to_csv(DATA_FILE, index=False)
    logging.info("Saved %d flights to %s", len(flights), DATA_FILE)
    plot_data(flights)
    return flights


def train(flights: pd.DataFrame):
    route = flights[(flights.origin == ORIGIN) & (flights.destination == TRAINING_DESTINATION)]
    model, evaluation = train_model(route)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    logging.info("Saved model to %s", MODEL_FILE)
    scenarios = price_scenarios(model, route.iloc[0], route.price.mean(), 0.5)
    logging.info("Best training example fare: €%.2f", best_fare(scenarios).price)
    plot_training(model, evaluation, scenarios)
    return model


def optimize(model, flights: pd.DataFrame):
    predictions = predict_demand(model, flights, ANALYSIS_DATE, ORIGIN)
    logging.info("Forecast for %s on %s\n%s", ORIGIN, ANALYSIS_DATE,
                 predictions[["destination", "price", "demand"]].round(2).to_string(index=False))
    plan = optimize_fleet(predictions, FLEET, FLIGHT_HOURS)
    logging.info("Assignments\n%s", plan.round(2).to_string(index=False))
    logging.info("Routes served: %d/%d | Unserved demand: %d | Revenue: €%.2f | Cost: €%.2f | Profit: €%.2f",
                 len(plan), len(predictions), predictions.demand.sum() - plan.passengers.sum(),
                 plan.revenue.sum(), plan.cost.sum(), plan.profit.sum())
    busiest = predictions.loc[predictions.demand.idxmax()]
    scenarios = price_scenarios(model, busiest, busiest.price, 0.3, match_competitor=True)
    best = best_fare(scenarios)
    logging.info("Best tested fare to %s: €%.2f | Expected revenue: €%.2f",
                 busiest.destination, best.price, best.revenue)
    plot_plan(predictions, plan, scenarios, busiest.destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "generate", "train", "optimize"])
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if stage in ("all", "generate"):
        flights = generate()
    else:
        if not DATA_FILE.is_file():
            parser.error("Missing flight data. Run 'python main.py generate' first.")
        flights = pd.read_csv(DATA_FILE, parse_dates=["date"])
    if stage in ("all", "train"):
        model = train(flights)
    elif stage == "optimize":
        if not MODEL_FILE.is_file():
            parser.error("Missing model. Run 'python main.py train' first.")
        model = joblib.load(MODEL_FILE)
    if stage in ("all", "optimize"):
        optimize(model, flights)
    logging.info("Figures saved to %s", FIGURES)


if __name__ == "__main__":
    main()
