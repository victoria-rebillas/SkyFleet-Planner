import unittest

import pandas as pd

from config.fleet import Aircraft
from src.optimization.fleet_assignment import optimize_fleet


class FleetTests(unittest.TestCase):
    def test_capacity_availability_and_route_uniqueness(self):
        routes = pd.DataFrame({
            "destination": ["A", "B", "C"], "price": [50, 30, 20], "demand": [200, 80, 80],
        })
        fleet = {"small": Aircraft(80, 1, 100), "large": Aircraft(100, 1, 200)}
        plan = optimize_fleet(routes, fleet, {"A": 1, "B": 1, "C": 1})
        self.assertEqual(dict(zip(plan.destination, plan.aircraft)), {"A": "large", "B": "small"})
        self.assertEqual(plan.passengers.sum(), 180)
        self.assertEqual(plan.profit.sum(), 7100)

    def test_unprofitable_route_is_optional(self):
        routes = pd.DataFrame({"destination": ["A"], "price": [1], "demand": [1]})
        plan = optimize_fleet(routes, {"jet": Aircraft(80, 1, 100)}, {"A": 1})
        self.assertTrue(plan.empty)
        self.assertEqual(plan.profit.sum(), 0)
