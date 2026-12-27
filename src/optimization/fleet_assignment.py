import logging

import pandas as pd
import pulp as pl

from config.fleet import Aircraft


def optimize_fleet(predictions: pd.DataFrame, fleet: dict[str, Aircraft],
                   flight_hours: dict[str, float]) -> pd.DataFrame:
    """Maximize daily profit with at most one aircraft per destination."""
    if predictions.empty or not fleet:
        raise ValueError("Provide at least one route and one aircraft type.")
    problem = pl.LpProblem("Fleet_assignment", pl.LpMaximize)
    routes = predictions.set_index("destination", verify_integrity=True)
    variables = {}
    options = {}
    for destination, route in routes.iterrows():
        for name, aircraft in fleet.items():
            key = name, destination
            variables[key] = problem.add_variable(f"assign_{name}_{destination}", cat=pl.LpBinary)
            passengers = min(route.demand, aircraft.capacity)
            revenue = passengers * route.price
            cost = aircraft.hourly_cost * flight_hours[destination]
            options[key] = {
                "destination": destination, "aircraft": name, "capacity": aircraft.capacity,
                "demand": route.demand, "passengers": passengers, "price": route.price,
                "load_pct": 100 * passengers / aircraft.capacity,
                "revenue": revenue, "cost": cost, "profit": revenue - cost,
            }

    problem += pl.lpSum(options[key]["profit"] * var for key, var in variables.items())
    for name, aircraft in fleet.items():
        problem += pl.lpSum(variables[name, dest] for dest in routes.index) <= aircraft.count
    for dest in routes.index:
        problem += pl.lpSum(variables[name, dest] for name in fleet) <= 1

    solution = problem.solve(pl.COIN_CMD(msg=False, gapRel=0, gapAbs=0))
    if solution.status != pl.LpSolveStatus.Optimal:
        raise RuntimeError(f"Fleet optimization failed: {solution.status_str}")
    logging.info("Fleet optimization: %s", solution.status_str)
    selected = [options[key] for key, var in variables.items() if var.value() > 0.5]
    return pd.DataFrame(selected, columns=next(iter(options.values())))
