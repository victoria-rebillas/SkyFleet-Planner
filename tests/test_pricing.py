import unittest

from sklearn.dummy import DummyRegressor

from src.data.generator import generate_flight_data
from src.optimization.pricing import best_fare, price_scenarios
from src.prediction.preprocessing import features


class PricingTests(unittest.TestCase):
    def test_maximum_revenue_with_constant_demand(self):
        flights = generate_flight_data(end_date="2023-01-01")
        model = DummyRegressor(strategy="constant", constant=20)
        model.fit(features(flights), flights.actual_demand)
        scenarios = price_scenarios(model, flights.iloc[0], 100, 0.3)
        best = best_fare(scenarios)
        self.assertAlmostEqual(best.price, 130)
        self.assertAlmostEqual(best.revenue, 2600)
